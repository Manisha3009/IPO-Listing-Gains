"""Aggregations for the dashboard pages."""
from __future__ import annotations

import pandas as pd
from sqlalchemy import select

from database.connection import Database
from database.models import Ipo
from src.config import CATEGORIES, gain_to_category
from src.features.feature_engineering import SIZE_LABELS, add_date_features, issue_size_category

COLUMNS = (
    Ipo.id, Ipo.company_name, Ipo.symbol, Ipo.sector, Ipo.issue_price, Ipo.issue_size_cr, Ipo.gmp,
    Ipo.qib_subscription, Ipo.nii_subscription, Ipo.retail_subscription, Ipo.total_subscription,
    Ipo.listing_date, Ipo.actual_listing_price, Ipo.actual_listing_gain_pct,
    Ipo.listing_close_price, Ipo.is_synthetic,
)


def load_listed(database: Database) -> pd.DataFrame:
    query = select(*COLUMNS).where(Ipo.actual_listing_gain_pct.is_not(None))
    with database.session() as session:
        rows = session.execute(query).all()
    frame = pd.DataFrame(rows, columns=[c.key for c in COLUMNS])
    frame["listing_date"] = pd.to_datetime(frame["listing_date"])
    return frame.sort_values("listing_date").reset_index(drop=True)


def _records(frame: pd.DataFrame) -> list[dict]:
    clean = frame.astype(object).where(frame.notna(), None)
    return clean.to_dict("records")


def _summary(group: pd.DataFrame) -> dict:
    gains = group["actual_listing_gain_pct"]
    return {
        "ipos": len(group),
        "average_gain": round(float(gains.mean()), 2),
        "median_gain": round(float(gains.median()), 2),
        "positive_share": round(float((gains > 0).mean()), 4),
    }


def _named(row: pd.Series) -> dict:
    return {
        "company_name": row["company_name"],
        "gain_pct": round(float(row["actual_listing_gain_pct"]), 2),
        "listing_date": row["listing_date"].strftime("%Y-%m-%d"),
    }


def overview(database: Database) -> dict:
    frame = load_listed(database)
    if frame.empty:
        return {"total_ipos": 0, "data_label": "empty"}
    gains = frame["actual_listing_gain_pct"]
    recent = frame.tail(10).iloc[::-1].copy()
    recent["listing_date"] = recent["listing_date"].dt.strftime("%Y-%m-%d")
    recent["category"] = recent["actual_listing_gain_pct"].map(gain_to_category)
    counts = gains.map(gain_to_category).value_counts()
    synthetic = frame["is_synthetic"].mean()
    return {
        "total_ipos": len(frame),
        "average_gain": round(float(gains.mean()), 2),
        "median_gain": round(float(gains.median()), 2),
        "positive_share": round(float((gains > 0).mean()), 4),
        "highest": _named(frame.loc[gains.idxmax()]),
        "lowest": _named(frame.loc[gains.idxmin()]),
        "first_listing": frame["listing_date"].min().strftime("%Y-%m-%d"),
        "last_listing": frame["listing_date"].max().strftime("%Y-%m-%d"),
        "category_counts": {c: int(counts.get(c, 0)) for c in CATEGORIES},
        "data_label": "synthetic" if synthetic == 1 else ("mixed" if synthetic > 0 else "real"),
        "recent": _records(
            recent[["id", "company_name", "sector", "listing_date", "issue_price",
                    "actual_listing_price", "actual_listing_gain_pct", "category"]]
        ),
    }


def _filter_years(frame: pd.DataFrame, first: int | None, last: int | None) -> pd.DataFrame:
    years = frame["listing_date"].dt.year
    if first is not None:
        frame = frame[years >= first]
    if last is not None:
        frame = frame[frame["listing_date"].dt.year <= last]
    return frame


def sectors(database: Database, first_year: int | None, last_year: int | None) -> list[dict]:
    frame = _filter_years(load_listed(database), first_year, last_year)
    rows = [{"sector": name, **_summary(group)} for name, group in frame.groupby("sector")]
    return sorted(rows, key=lambda row: row["median_gain"], reverse=True)


def trends(database: Database, first_year: int | None, last_year: int | None) -> dict:
    frame = add_date_features(_filter_years(load_listed(database), first_year, last_year))
    frame["size_category"] = issue_size_category(frame["issue_size_cr"]).astype(str)
    by_size = {name: group for name, group in frame.groupby("size_category")}
    return {
        "yearly": [
            {"year": int(year), **_summary(group)} for year, group in frame.groupby("listing_year")
        ],
        "monthly": [
            {"month": month, **_summary(group)} for month, group in frame.groupby("listing_month")
        ],
        "issue_size": [
            {"size": label, **_summary(by_size[label])} for label in SIZE_LABELS if label in by_size
        ],
    }


def demand(database: Database, first_year: int | None, last_year: int | None) -> list[dict]:
    """Points for the subscription and GMP scatter charts."""
    frame = _filter_years(load_listed(database), first_year, last_year)
    frame = frame.assign(
        gmp_pct=(100 * frame["gmp"] / frame["issue_price"]).round(2),
        listing_date=frame["listing_date"].dt.strftime("%Y-%m-%d"),
    )
    columns = ["company_name", "sector", "listing_date", "issue_size_cr", "qib_subscription",
               "nii_subscription", "retail_subscription", "total_subscription", "gmp_pct",
               "actual_listing_gain_pct"]
    return _records(frame[columns])
