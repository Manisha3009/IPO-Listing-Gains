"""Dataset schema, type conversion, validation rules and cleaning."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import IPO_TYPES, SECTORS, SENTIMENTS

# The 23 columns of the project specification, in order.
SPEC_COLUMNS: tuple[str, ...] = (
    "company_name", "symbol", "sector", "ipo_type", "issue_price", "issue_size_cr",
    "fresh_issue_cr", "ofs_cr", "gmp", "qib_subscription", "nii_subscription",
    "retail_subscription", "employee_subscription", "total_subscription", "pe_ratio",
    "revenue_growth", "profit_growth", "debt_to_equity", "market_sentiment",
    "market_index_performance", "listing_date", "actual_listing_price",
    "actual_listing_gain_pct",
)
# Extra columns that make timing, provenance and data origin explicit.
META_COLUMNS: tuple[str, ...] = (
    "open_date", "close_date", "close_date_estimated", "gmp_as_of", "gmp_source",
    "subscription_as_of",
    "market_index_performance_at_close", "market_sentiment_at_close",
    "listing_close_price", "data_source", "is_synthetic",
)
CANONICAL_COLUMNS: list[str] = [*SPEC_COLUMNS, *META_COLUMNS]

DATE_COLUMNS = ("listing_date", "open_date", "close_date", "gmp_as_of", "subscription_as_of")
TEXT_COLUMNS = (
    "company_name", "symbol", "sector", "ipo_type", "market_sentiment",
    "market_sentiment_at_close", "data_source", "gmp_source",
)
BOOL_COLUMNS = ("close_date_estimated", "is_synthetic")
NUMERIC_COLUMNS = tuple(
    c for c in CANONICAL_COLUMNS if c not in (*DATE_COLUMNS, *TEXT_COLUMNS, *BOOL_COLUMNS)
)
REQUIRED_COLUMNS = ("company_name", "issue_price", "issue_size_cr", "listing_date")

# Hard limits. A value outside them is treated as an entry error, not as an outlier.
HARD_RANGES: dict[str, tuple[float, float]] = {
    "issue_price": (1, 100_000),
    "issue_size_cr": (1, 100_000),
    "fresh_issue_cr": (0, 100_000),
    "ofs_cr": (0, 100_000),
    "gmp": (-10_000, 50_000),
    "qib_subscription": (0, 2_000),
    "nii_subscription": (0, 5_000),
    "retail_subscription": (0, 5_000),
    "employee_subscription": (0, 2_000),
    "total_subscription": (0, 3_000),
    "pe_ratio": (-1_000, 2_000),
    "revenue_growth": (-100, 5_000),
    "profit_growth": (-10_000, 10_000),
    "debt_to_equity": (-50, 250),
    "market_index_performance": (-60, 60),
    "market_index_performance_at_close": (-60, 60),
    "actual_listing_price": (0.01, 1_000_000),
    "listing_close_price": (0.01, 1_000_000),
    "actual_listing_gain_pct": (-100, 1_000),
}

ALIASES: dict[str, str] = {
    "ipo_company_name": "company_name", "company": "company_name", "ipo_name": "company_name",
    "ipo_symbol": "symbol", "ticker": "symbol",
    "ipo_sector": "sector",
    "price": "issue_price", "issue_price_rs": "issue_price",
    "issue_size": "issue_size_cr", "issue_size_rs_cr": "issue_size_cr",
    "issue_amount_rs_cr": "issue_size_cr",
    "fresh_issue": "fresh_issue_cr", "fresh_issue_amount": "fresh_issue_cr",
    "ofs": "ofs_cr", "offer_for_sale": "ofs_cr", "offer_for_sale_amount": "ofs_cr",
    "grey_market_premium": "gmp", "gmp_rs": "gmp",
    "qib": "qib_subscription", "subscription_qib": "qib_subscription",
    "nii": "nii_subscription", "hni": "nii_subscription", "subscription_hni": "nii_subscription",
    "retail": "retail_subscription", "rii": "retail_subscription",
    "subscription_rii": "retail_subscription",
    "employee": "employee_subscription",
    "total": "total_subscription", "subscription_total": "total_subscription",
    "p_e_ratio": "pe_ratio", "p_e": "pe_ratio", "pe": "pe_ratio",
    "revenue_growth_pct": "revenue_growth", "profit_growth_pct": "profit_growth",
    "debt_equity": "debt_to_equity", "debt_to_equity_ratio": "debt_to_equity",
    "sentiment": "market_sentiment",
    "market_index_performance_pct": "market_index_performance",
    "opening_date": "open_date", "issue_open_date": "open_date",
    "closing_date": "close_date", "issue_close_date": "close_date",
    "listed_on": "listing_date", "date_of_listing": "listing_date",
    "listing_price": "actual_listing_price", "listing_open": "actual_listing_price",
    "listing_gain": "actual_listing_gain_pct", "listing_gain_pct": "actual_listing_gain_pct",
    "actual_listing_gain": "actual_listing_gain_pct",
    "actual_listing_gain_percentage": "actual_listing_gain_pct",
}


def readable(value: float) -> str:
    """Format a number for people: 60,000 instead of 6e+04."""
    return f"{value:,.0f}" if abs(value) >= 100 or value == int(value) else f"{value:,.2f}"


def snake_case(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename known aliases, add missing canonical columns and convert types."""
    renamed = {}
    for column in frame.columns:
        key = snake_case(column)
        renamed[column] = ALIASES.get(key, key)
    frame = frame.rename(columns=renamed)
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()

    for column in CANONICAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    for column in NUMERIC_COLUMNS:
        values = frame[column]
        if values.dtype.kind not in "fiu":
            values = values.astype("string").str.replace(r"[,%₹x]", "", regex=True).str.strip()
        frame[column] = pd.to_numeric(values, errors="coerce").astype(float)
    for column in DATE_COLUMNS:
        if frame[column].dtype.kind != "M":
            text = frame[column].astype("string")
            iso = pd.to_datetime(text, errors="coerce", format="ISO8601")
            other = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
            frame[column] = iso.fillna(other)
        frame[column] = frame[column].astype("datetime64[ns]")
    for column in TEXT_COLUMNS:
        text = frame[column].astype("string").str.strip().astype(object)
        frame[column] = text.where(text.notna() & (text != ""), None)
    for column in BOOL_COLUMNS:
        lowered = frame[column].astype("string").str.lower()
        frame[column] = lowered.isin(["true", "1", "1.0", "yes"])
    return frame


@dataclass
class ValidationReport:
    rows: int = 0
    valid_rows: int = 0
    duplicate_rows: int = 0
    missing_required_columns: list[str] = field(default_factory=list)
    unknown_columns: list[str] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    missing_values: dict[str, int] = field(default_factory=dict)
    outliers: dict[str, int] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not self.missing_required_columns and self.valid_rows > 0

    def add(self, row: int, column: str, problem: str) -> None:
        self.issues.append({"row": row, "column": column, "problem": problem})

    def to_dict(self, max_issues: int = 100) -> dict:
        return {
            "is_valid": self.is_valid,
            "rows": self.rows,
            "valid_rows": self.valid_rows,
            "duplicate_rows": self.duplicate_rows,
            "missing_required_columns": self.missing_required_columns,
            "unknown_columns": self.unknown_columns,
            "issue_count": len(self.issues),
            "issues": self.issues[:max_issues],
            "missing_values": self.missing_values,
            "outliers": self.outliers,
        }


def detect_outliers(values: pd.Series, factor: float = 3.0) -> pd.Series:
    """Flag values beyond ``factor`` interquartile ranges. Flagged rows are kept."""
    clean = values.dropna()
    if len(clean) < 10:
        return pd.Series(False, index=values.index)
    q1, q3 = clean.quantile([0.25, 0.75])
    spread = q3 - q1
    if spread == 0:
        return pd.Series(False, index=values.index)
    return (values < q1 - factor * spread) | (values > q3 + factor * spread)


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Convert types, blank out invalid values and drop unusable or repeated rows.

    Rows are dropped only if a required value is missing or invalid. An invalid value in
    an optional column is replaced by a blank, and the model handles it as missing.
    """
    report = ValidationReport(rows=len(raw))
    supplied = {ALIASES.get(snake_case(c), snake_case(c)) for c in raw.columns}
    report.missing_required_columns = [c for c in REQUIRED_COLUMNS if c not in supplied]
    report.unknown_columns = sorted(supplied - set(CANONICAL_COLUMNS))
    frame = normalise_columns(raw)[CANONICAL_COLUMNS].reset_index(drop=True)
    if report.missing_required_columns:
        return frame.iloc[0:0], report

    duplicated = frame.duplicated(["company_name", "listing_date"], keep="first")
    report.duplicate_rows = int(duplicated.sum())
    keep = ~duplicated

    for column in REQUIRED_COLUMNS:
        for row in frame.index[frame[column].isna() & keep]:
            report.add(int(row) + 1, column, "missing or unreadable required value")
        keep &= frame[column].notna()

    for column, (low, high) in HARD_RANGES.items():
        bad = frame[column].notna() & ~frame[column].between(low, high)
        for row, value in frame.loc[bad, column].items():
            problem = f"{readable(value)} is outside {readable(low)} to {readable(high)}"
            report.add(int(row) + 1, column, problem)
        if column in REQUIRED_COLUMNS:
            keep &= ~bad
        frame.loc[bad, column] = np.nan

    for column, allowed in (
        ("sector", SECTORS), ("ipo_type", IPO_TYPES), ("market_sentiment", SENTIMENTS),
        ("market_sentiment_at_close", SENTIMENTS),
    ):
        lookup = {value.lower(): value for value in allowed}
        matched = frame[column].map(
            lambda v, table=lookup: table.get(str(v).lower()) if v is not None else None
        )
        bad = frame[column].notna() & matched.isna()
        for row in frame.index[bad]:
            report.add(int(row) + 1, column, f"'{frame.at[row, column]}' is not a known value")
        frame[column] = matched.astype(object).where(matched.notna(), None)

    wrong_order = frame["open_date"].notna() & (frame["open_date"] >= frame["listing_date"])
    for row in frame.index[wrong_order]:
        report.add(int(row) + 1, "open_date", "opening date is not before the listing date")
    frame.loc[wrong_order, ["open_date", "close_date"]] = pd.NaT

    # GMP or subscription published on or after listing would leak the outcome.
    for stamp, columns in (
        ("gmp_as_of", ["gmp"]),
        ("subscription_as_of",
         ["qib_subscription", "nii_subscription", "retail_subscription", "total_subscription"]),
    ):
        late = frame[stamp].notna() & (frame[stamp] >= frame["listing_date"])
        for row in frame.index[late]:
            report.add(int(row) + 1, stamp, "recorded on or after listing, value removed")
        frame.loc[late, columns] = np.nan

    # The gain is always recomputed so that it cannot disagree with the prices.
    computed = (frame["actual_listing_price"] / frame["issue_price"] - 1) * 100
    supplied_gain = frame["actual_listing_gain_pct"]
    disagree = computed.notna() & supplied_gain.notna() & ((computed - supplied_gain).abs() > 0.5)
    for row in frame.index[disagree]:
        report.add(int(row) + 1, "actual_listing_gain_pct", "did not match the prices, recomputed")
    frame["actual_listing_gain_pct"] = computed.round(4).fillna(supplied_gain)

    cleaned = frame[keep].reset_index(drop=True)
    report.valid_rows = len(cleaned)
    report.missing_values = {
        c: int(n) for c, n in cleaned[list(SPEC_COLUMNS)].isna().sum().items() if n
    }
    for column in NUMERIC_COLUMNS:
        count = int(detect_outliers(cleaned[column]).sum())
        if count:
            report.outliers[column] = count
    return cleaned, report
