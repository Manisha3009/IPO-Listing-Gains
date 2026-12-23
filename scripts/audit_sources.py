"""Audit third-party IPO data against exchange-based records and write docs/data_audit.json.

Run ``python scripts/prepare_data.py --audit`` first so that the audit files exist.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RAW_DIR, REAL_DATASET, ROOT  # noqa: E402
from src.data.ingestion import load_dataset, normalise_name  # noqa: E402


def audit_moneycontrol(reference: pd.DataFrame) -> dict:
    """The widely copied 319-row file reports the listing-day close versus issue price."""
    mirror = pd.read_csv(RAW_DIR / "moneycontrol_mirror.csv")
    mirror.columns = [c.strip() for c in mirror.columns]
    mirror["listed"] = pd.to_datetime(mirror["Date"], format="%d/%m/%y")
    mirror["prefix"] = mirror["IPOName"].map(normalise_name).str[:7]
    reference = reference.assign(prefix=reference["key"].str[:7])
    joined = mirror.merge(reference, on="prefix")
    joined = joined[(joined["listed"] - joined["listing_date"]).dt.days.abs() <= 3]
    joined = joined[(joined["Issue_Price"] - joined["issue_price"]).abs() <= 1]
    truth = (joined["listing_close_price"] / joined["issue_price"] - 1) * 100
    gap = (joined["Listing_Gains_Percent"] - truth).abs()
    worst = joined.assign(true_gain=truth.round(2), gap=gap).nlargest(8, "gap")
    return {
        "rows_in_file": len(mirror),
        "rows_matched": len(joined),
        "wrong_by_more_than_5_points": int((gap > 5).sum()),
        "wrong_by_more_than_30_points": int((gap > 30).sum()),
        "examples": worst[["company_name", "Listing_Gains_Percent", "true_gain"]]
        .rename(columns={"Listing_Gains_Percent": "file_says", "true_gain": "exchange_close_says"})
        .to_dict("records"),
    }


def audit_gmp_mirror(reference: pd.DataFrame) -> dict:
    mirror = pd.read_csv(RAW_DIR / "gmp_fundamentals_2022_2026.csv")
    mirror["key"] = mirror["company"].str.replace(r"IPO$", "", regex=True).map(normalise_name)
    rupee_pct = mirror["gmp_day3_rs"] / mirror["issue_price"] * 100
    mirror["columns_disagree"] = (rupee_pct - mirror["gmp_day3_pct"]).abs() > 1
    joined = mirror.merge(reference[["key", "issue_size_cr"]], on="key", suffixes=("", "_ref"))
    joined["size_ok"] = (joined["issue_size_cr"] / joined["issue_size_cr_ref"] - 1).abs() <= 0.05
    pe = mirror.set_index("company")["ipo_pe"]
    return {
        "share_of_issue_sizes_that_match_by_year": joined.groupby("year")["size_ok"]
        .mean().round(3).to_dict(),
        "rows_where_gmp_rupees_and_percent_disagree_by_year": mirror.groupby("year")[
            "columns_disagree"].sum().to_dict(),
        "pe_given_for_loss_making_companies": {
            name: float(pe[name]) for name in ("SwiggyIPO", "DelhiveryIPO") if name in pe.index
        },
    }


def audit_listing_prices(reference: pd.DataFrame) -> dict:
    tracker = pd.read_csv(RAW_DIR / "gmptoday_accuracy.csv")
    tracker["key"] = tracker["name"].map(normalise_name)
    joined = tracker.merge(reference, on="key", suffixes=("_tracker", ""))
    same = (joined["listing_price"] / joined["actual_listing_price"] - 1).abs() <= 0.02
    return {"ipos_compared": len(joined), "listing_prices_within_2_percent": round(same.mean(), 3)}


def main() -> None:
    reference = load_dataset(REAL_DATASET)
    reference["key"] = reference["company_name"].map(normalise_name)
    report = {
        "moneycontrol_mirror": audit_moneycontrol(reference),
        "gmp_fundamentals_mirror": audit_gmp_mirror(reference),
        "independent_listing_price_check": audit_listing_prices(reference),
    }
    path = ROOT / "docs" / "data_audit.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
