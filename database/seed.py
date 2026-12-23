"""Load a processed dataset into the database."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, func, insert, select

from database.connection import Database
from database.models import Ipo, IpoFeature
from src.config import REAL_DATASET, SCENARIOS, SYNTHETIC_DATASET
from src.data.ingestion import load_dataset
from src.data.validation import BOOL_COLUMNS, CANONICAL_COLUMNS, DATE_COLUMNS
from src.features.feature_engineering import (
    ListingHistory,
    build_training_features,
    prediction_dates,
)

logger = logging.getLogger(__name__)


def _clean(value):
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def frame_to_records(frame: pd.DataFrame) -> list[dict]:
    """Convert a canonical frame to plain Python values the database accepts."""
    records = []
    for row in frame[CANONICAL_COLUMNS].to_dict("records"):
        record = {}
        for column, value in row.items():
            if column in DATE_COLUMNS:
                record[column] = None if pd.isna(value) else pd.Timestamp(value).date()
            elif column in BOOL_COLUMNS:
                record[column] = bool(value)
            else:
                record[column] = _clean(value)
        records.append(record)
    return records


def insert_ipos(database: Database, frame: pd.DataFrame, replace: bool = False) -> int:
    """Insert rows that are not stored yet and compute their features."""
    with database.session() as session:
        if replace:
            session.execute(delete(IpoFeature))
            session.execute(delete(Ipo))
        existing = set(session.execute(select(Ipo.company_name, Ipo.listing_date)).all())
        records = [
            r for r in frame_to_records(frame)
            if (r["company_name"], r["listing_date"]) not in existing
        ]
        if not records:
            return 0
        session.execute(insert(Ipo), records)
        session.flush()
        ids = {
            (name, listed): ipo_id
            for ipo_id, name, listed in session.execute(
                select(Ipo.id, Ipo.company_name, Ipo.listing_date)
            )
        }
        session.execute(insert(IpoFeature), _feature_records(frame, ids, records))
    return len(records)


def _feature_records(frame: pd.DataFrame, ids: dict, inserted: list[dict]) -> list[dict]:
    keys = {(r["company_name"], r["listing_date"]) for r in inserted}
    history = ListingHistory.from_frame(frame)
    rows = []
    for scenario in SCENARIOS:
        features = build_training_features(frame, scenario, history)
        dates = prediction_dates(frame, scenario)
        for position, values in enumerate(features.to_dict("records")):
            source = frame.iloc[position]
            key = (source["company_name"], source["listing_date"].date())
            if key not in keys:
                continue
            when = dates.iloc[position]
            rows.append(
                {
                    "ipo_id": ids[key],
                    "scenario": scenario,
                    "prediction_date": None if pd.isna(when) else when.date(),
                    "values": {
                        name: round(v, 6) if isinstance(v, float) and math.isfinite(v)
                        else (_clean(v))
                        for name, v in values.items()
                    },
                }
            )
    return rows


def choose_dataset() -> Path:
    if REAL_DATASET.exists():
        return REAL_DATASET
    logger.warning("Real dataset not found, using the clearly labelled synthetic sample.")
    return SYNTHETIC_DATASET


def seed_if_needed(database: Database, path: Path | None = None) -> int:
    """Fill an empty database. Synthetic rows are replaced once real data is available."""
    path = path or choose_dataset()
    with database.session() as session:
        total = session.scalar(select(func.count()).select_from(Ipo)) or 0
        real = session.scalar(
            select(func.count()).select_from(Ipo).where(Ipo.is_synthetic.is_(False))
        ) or 0
    upgrade = total > 0 and real == 0 and path == REAL_DATASET
    if total > 0 and not upgrade:
        return 0
    count = insert_ipos(database, load_dataset(path), replace=upgrade)
    logger.info("seeded %d IPO records from %s", count, path.name)
    return count
