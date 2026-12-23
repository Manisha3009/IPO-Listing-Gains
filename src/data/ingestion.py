"""Data ingestion: pinned downloads, source merging and file loading.

``build_real_dataset`` turns the raw source files into one table with a fixed schema.
No value is invented here: anything a source does not provide stays empty.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config import CONFIG_DIR, RAW_DIR
from src.data.validation import CANONICAL_COLUMNS, normalise_columns

logger = logging.getLogger(__name__)

LOCK_FILE = CONFIG_DIR / "data_sources.lock.json"
MAX_LISTING_GAP_DAYS = 60
_NAME_NOISE = re.compile(r"\b(ltd|limited|ipo|the|india|company|co|private|pvt|and)\b")


# ------------------------------------------------------------------------- downloading
def load_source_config() -> dict:
    return yaml.safe_load((CONFIG_DIR / "data_sources.yaml").read_text(encoding="utf-8"))


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def download_sources(
    dest: Path = RAW_DIR, include_audit: bool = False, update_lock: bool = False
) -> list[Path]:
    """Download every pinned source file and verify its checksum.

    Files that already exist with the right checksum are not downloaded again.
    """
    import requests

    config = load_source_config()
    lock = json.loads(LOCK_FILE.read_text()) if LOCK_FILE.exists() else {}
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for source in config["sources"]:
        if source.get("audit_only") and not include_audit:
            continue
        target = dest / source["file"]
        expected = lock.get(source["id"])
        if target.exists() and expected == _sha256(target.read_bytes()):
            logger.info("%s already present and verified", source["id"])
            written.append(target)
            continue

        refs = [source["commit"]]
        if source.get("allow_head_fallback"):
            refs.append("HEAD")
        content = None
        for ref in refs:
            url = f"{config['base_url']}/{source['repo']}/{ref}/{source['path']}"
            response = requests.get(url, timeout=60)
            if response.status_code != 200:
                logger.warning("%s: HTTP %s at ref %s", source["id"], response.status_code, ref)
                continue
            content = response.content
            pinned = ref == source["commit"]
            if pinned and expected and _sha256(content) != expected and not update_lock:
                raise ValueError(
                    f"Checksum mismatch for {source['id']}. The upstream file changed. "
                    "Review it before running with --update-lock."
                )
            if not pinned:
                logger.warning("%s: pinned commit unavailable, using HEAD", source["id"])
            break
        if content is None:
            raise RuntimeError(
                f"Could not download {source['id']}. See docs/data_sources.md for alternatives."
            )
        target.write_bytes(content)
        written.append(target)
        if update_lock:
            lock[source["id"]] = _sha256(content)
        logger.info("downloaded %s (%d bytes)", source["id"], len(content))

    if update_lock:
        LOCK_FILE.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    return written


# --------------------------------------------------------------------------- utilities
def normalise_name(name: str) -> str:
    """Reduce a company name to a join key, e.g. 'Swiggy Ltd.' -> 'swiggy'."""
    text = re.sub(r"\(.*?\)", " ", str(name).lower())
    text = re.sub(r"[^a-z0-9& ]", " ", text)
    text = _NAME_NOISE.sub(" ", text).replace("&", " ")
    return re.sub(r"\s+", "", text)


def _to_number(series: pd.Series) -> pd.Series:
    if series.dtype.kind in "fi":
        return series.astype(float)
    cleaned = series.astype("string").str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def _load_index(path: Path) -> pd.DataFrame:
    raw = pd.read_parquet(path)
    if "Date" not in raw.columns:
        raw = raw.reset_index()
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["Date"]).dt.tz_localize(None).dt.normalize(),
            "close": raw["Close"].astype(float),
        }
    )
    return frame.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)


def index_context(as_of: pd.Series, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Index return and sentiment using only closes on or before each as-of date.

    Nifty 50 is used wherever 50 days of its history exist. The Sensex covers the
    earlier issues, because the Nifty file starts in September 2007.
    """
    nifty = _load_index(raw_dir / "nifty_50.parquet")
    sensex = _load_index(raw_dir / "sensex.parquet")
    nifty_from = nifty["date"].iloc[0] + pd.Timedelta(days=100)
    rows = []
    for date in as_of:
        table = nifty if pd.notna(date) and date >= nifty_from else sensex
        rows.append(_index_row(table, date))
    return pd.DataFrame(rows, index=as_of.index)


def _index_row(table: pd.DataFrame, date: pd.Timestamp) -> dict:
    empty = {"market_index_performance": np.nan, "market_sentiment": None}
    if pd.isna(date):
        return empty
    position = int(table["date"].searchsorted(date, side="right")) - 1
    if position < 50:
        return empty
    closes = table["close"].to_numpy()
    last = closes[position]
    start = int(table["date"].searchsorted(date - pd.Timedelta(days=30), side="right")) - 1
    change_30d = (last / closes[start] - 1) * 100
    average_50d = closes[position - 49 : position + 1].mean()
    return {
        "market_index_performance": round(float(change_30d), 3),
        "market_sentiment": classify_sentiment(change_30d, last / average_50d - 1),
    }


def classify_sentiment(change_30d_pct: float, gap_to_50d_average: float) -> str:
    """Rule used for historical rows, and shown to users next to the input.

    Bullish: index up more than 2% in 30 days and above its 50-day average.
    Bearish: index down more than 2% in 30 days and below its 50-day average.
    Neutral: everything else.
    """
    if change_30d_pct > 2 and gap_to_50d_average > 0:
        return "Bullish"
    if change_30d_pct < -2 and gap_to_50d_average < 0:
        return "Bearish"
    return "Neutral"


# ------------------------------------------------------------------- building the dataset
def _read_base(raw_dir: Path) -> pd.DataFrame:
    base = pd.read_csv(raw_dir / "ipo_master_2006_2025.csv")
    base = pd.DataFrame(
        {
            "company_name": base["Company_Name"].str.strip(),
            "open_date": pd.to_datetime(base["Opening Date"], errors="coerce"),
            "listing_date": pd.to_datetime(base["Listing Date"], errors="coerce"),
            "issue_price": _to_number(base["Issue_Price"]),
            "issue_size_cr": _to_number(base["Issue Amount  (Rs.cr.)"]),
            "qib_subscription": _to_number(base["QIB_Subscription"]),
            "nii_subscription": _to_number(base["NII_Subscription"]),
            "retail_subscription": _to_number(base["RII_Subscription"]),
            "total_subscription": _to_number(base["Total_Subscription"]),
            "actual_listing_price": _to_number(base["Listing_Open"]),
            "listing_close_price": _to_number(base["Listing_Close"]),
            "data_source": "exchange_export_2006_2025",
        }
    )

    parts = []
    for suffix in ("a", "b"):
        features = pd.read_csv(raw_dir / f"nse_features_2026_{suffix}.csv")
        outcomes = pd.read_csv(raw_dir / f"nse_outcomes_2026_{suffix}.csv")
        merged = features.merge(
            outcomes[["symbol", "listing_open", "listing_close"]],
            on="symbol", how="inner", validate="one_to_one",
        )
        parts.append(merged)
    official = pd.concat(parts, ignore_index=True).drop_duplicates("symbol")
    recent = pd.DataFrame(
        {
            "company_name": official["Company"].str.strip(),
            "symbol": official["symbol"],
            "open_date": pd.to_datetime(official["Opening Date"], errors="coerce"),
            "listing_date": pd.to_datetime(official["Listing Date"], errors="coerce"),
            "issue_price": official["Issue_Price"].astype(float),
            "issue_size_cr": official["Issue_Amount_Cr"].astype(float),
            "qib_subscription": official["QIB_Subscription"].astype(float),
            "nii_subscription": official["NII_Subscription"].astype(float),
            "retail_subscription": official["RII_Subscription"].astype(float),
            "total_subscription": official["Total_Subscription"].astype(float),
            "actual_listing_price": official["listing_open"].astype(float),
            "listing_close_price": official["listing_close"].astype(float),
            "data_source": "nse_notices_2026",
        }
    )
    return pd.concat([base, recent], ignore_index=True)


def _attach_register(frame: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Add symbol and issue closing date from the NSE register (2017 onwards)."""
    register = pd.read_csv(raw_dir / "nse_issue_register.csv")
    register["key"] = register["company_name"].map(normalise_name)
    register["listed"] = pd.to_datetime(register["date_of_listing"], errors="coerce")
    register["closes"] = pd.to_datetime(register["issue_end_date"], errors="coerce")
    register = register.dropna(subset=["listed"]).drop_duplicates(["key", "listed"])
    merged = frame.merge(
        register[["key", "listed", "symbol", "closes"]],
        left_on=["key", "listing_date"], right_on=["key", "listed"],
        how="left", suffixes=("", "_register"),
    )
    merged["symbol"] = merged["symbol"].fillna(merged["symbol_register"])
    valid = merged["closes"].between(merged["open_date"], merged["listing_date"], inclusive="left")
    estimated = merged["open_date"] + pd.offsets.BusinessDay(2)
    merged["close_date"] = merged["closes"].where(valid, estimated)
    merged["close_date_estimated"] = ~valid
    return merged.drop(columns=["listed", "symbol_register", "closes"])


def _gmp_candidates(raw_dir: Path) -> pd.DataFrame:
    """GMP from three trackers in order of trust, expressed as % of the issue price."""
    live = pd.read_csv(raw_dir / "paisatools_gmp.csv")
    live = pd.DataFrame(
        {"company": live["company"], "price": live["issue_price_inr"],
         "gmp": live["gmp_inr"], "gmp_source": "paisatools"}
    )
    final = pd.read_csv(raw_dir / "gmptoday_accuracy.csv")
    final = pd.DataFrame(
        {"company": final["name"], "price": final["issue_price"],
         "gmp": final["final_gmp"], "gmp_source": "gmptoday"}
    )
    # In the third source the rupee GMP columns are misaligned for 2024, while the
    # percentage columns agree with the other trackers. Only the percentage is used.
    third = pd.read_csv(raw_dir / "gmp_fundamentals_2022_2026.csv")
    third = pd.DataFrame(
        {"company": third["company"].str.replace(r"IPO$", "", regex=True),
         "price": third["issue_price"],
         "gmp": (third["gmp_day5_pct"] * third["issue_price"] / 100).round(2),
         "gmp_source": "ipogyani_mirror", "check_size": third["issue_size_cr"]}
    )
    table = pd.concat([live, final, third], ignore_index=True)
    table["key"] = table["company"].map(normalise_name)
    return table.dropna(subset=["gmp"])


def _attach_gmp(frame: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Add the last GMP before listing where a tracker row passes the trust test.

    A tracker row is accepted only if its issue price matches the exchange data within
    one rupee. The third source must also match the issue size within 5%, which rejects
    its scrambled 2022 rows.
    """
    table = _gmp_candidates(raw_dir)
    exchange = frame[["key", "listing_date", "issue_price", "issue_size_cr"]]
    joined = table.merge(exchange, on="key", how="inner")
    price_ok = (joined["price"] - joined["issue_price"]).abs() <= 1
    size_ok = joined["check_size"].isna() | (
        (joined["check_size"] / joined["issue_size_cr"] - 1).abs() <= 0.05
    )
    third = joined["gmp_source"] == "ipogyani_mirror"
    has_size = joined["check_size"].notna()
    recent = joined["listing_date"] >= "2023-01-01"
    accepted = joined[price_ok & recent & size_ok & (has_size | ~third)]
    accepted = accepted.drop_duplicates(["key", "listing_date"], keep="first")
    merged = frame.merge(
        accepted[["key", "listing_date", "gmp", "gmp_source"]],
        on=["key", "listing_date"], how="left",
    )
    day_before = merged["listing_date"] - pd.offsets.BusinessDay(1)
    merged["gmp_as_of"] = day_before.where(merged["gmp"].notna())
    return merged


def build_real_dataset(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict]:
    """Merge all sources and return (dataset, build report)."""
    frame = _read_base(raw_dir)
    report: dict = {"raw_rows": len(frame)}

    frame = frame.drop_duplicates()
    report["exact_duplicates_removed"] = report["raw_rows"] - len(frame)
    frame["key"] = frame["company_name"].map(normalise_name)

    labels = pd.read_csv(CONFIG_DIR / "sector_labels.csv", parse_dates=["listing_date"])
    frame = frame.merge(
        labels[["company_name", "listing_date", "sector", "offer_kind"]],
        on=["company_name", "listing_date"], how="left",
    )
    not_ipo = frame["offer_kind"].fillna("IPO") != "IPO"
    report["non_ipo_offers_removed"] = frame.loc[not_ipo, "offer_kind"].value_counts().to_dict()
    frame = frame[~not_ipo].drop(columns="offer_kind")

    gap = (frame["listing_date"] - frame["open_date"]).dt.days
    implausible = ~gap.between(1, MAX_LISTING_GAP_DAYS)
    report["implausible_dates_removed"] = frame.loc[implausible, "company_name"].tolist()
    frame = frame[~implausible]

    no_label = frame["actual_listing_price"].isna() | (frame["actual_listing_price"] <= 0)
    report["missing_label_removed"] = frame.loc[no_label, "company_name"].tolist()
    frame = frame[~no_label]

    before = len(frame)
    frame = frame.sort_values("data_source").drop_duplicates(["key", "listing_date"])
    report["repeat_records_removed"] = before - len(frame)

    frame = _attach_register(frame, raw_dir)
    frame = _attach_gmp(frame, raw_dir)

    # Scenario A sees the market the day before the issue opens, B when bidding closes.
    before_open = index_context(frame["open_date"] - pd.Timedelta(days=1), raw_dir)
    at_close = index_context(frame["close_date"], raw_dir)
    frame["market_index_performance"] = before_open["market_index_performance"]
    frame["market_sentiment"] = before_open["market_sentiment"]
    frame["market_index_performance_at_close"] = at_close["market_index_performance"]
    frame["market_sentiment_at_close"] = at_close["market_sentiment"]

    frame["ipo_type"] = "Mainboard"
    frame["subscription_as_of"] = frame["close_date"].where(frame["qib_subscription"].notna())
    frame["actual_listing_gain_pct"] = (
        (frame["actual_listing_price"] / frame["issue_price"] - 1) * 100
    ).round(4)
    frame["is_synthetic"] = False

    frame = normalise_columns(frame).sort_values(["open_date", "company_name"])
    frame = frame[CANONICAL_COLUMNS].reset_index(drop=True)
    report["final_rows"] = len(frame)
    report["gmp_by_source"] = frame["gmp_source"].value_counts().to_dict()
    report["coverage"] = frame.notna().mean().round(3).to_dict()
    report["first_listing"] = str(frame["listing_date"].min().date())
    report["last_listing"] = str(frame["listing_date"].max().date())
    return frame, report


# ----------------------------------------------------------------------- loading files
def read_table(path: Path | str | bytes, filename: str | None = None) -> pd.DataFrame:
    """Read a CSV or Excel file from disk or from uploaded bytes."""
    import io

    name = (filename or str(path)).lower()
    buffer = io.BytesIO(path) if isinstance(path, bytes) else path
    if name.endswith(".csv"):
        return pd.read_csv(buffer)
    if name.endswith((".xlsx", ".xlsm")):
        return pd.read_excel(buffer, engine="openpyxl")
    raise ValueError("Unsupported file type. Use .csv or .xlsx.")


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a processed dataset with the canonical column types."""
    return normalise_columns(pd.read_csv(path))
