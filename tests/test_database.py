"""Schema, seeding and transactions on SQLite and optionally PostgreSQL."""
from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func, inspect, select

from database.connection import normalise_url
from database.models import Base, Ipo, IpoFeature, Prediction
from database.seed import insert_ipos
from scripts.export_schema import render


def count(database, model) -> int:
    with database.session() as session:
        return session.scalar(select(func.count()).select_from(model))


def test_all_tables_exist(database):
    expected = {"ipos", "ipo_features", "predictions", "model_versions", "training_history",
                "dataset_uploads"}
    assert expected == set(inspect(database.engine).get_table_names())
    assert database.is_healthy()


def test_seeding_is_repeatable(database, synthetic):
    part = synthetic.head(30)
    assert insert_ipos(database, part) == 30
    assert insert_ipos(database, part) == 0
    assert count(database, Ipo) == 30
    assert count(database, IpoFeature) == 60
    assert insert_ipos(database, synthetic.head(35)) == 5
    assert insert_ipos(database, part.head(10), replace=True) == 10
    assert count(database, Ipo) == 10


def test_deleting_an_ipo_removes_its_features(database, synthetic):
    insert_ipos(database, synthetic.head(2))
    with database.session() as session:
        session.delete(session.scalars(select(Ipo).limit(1)).one())
    assert count(database, IpoFeature) == 2


def test_failed_transaction_is_rolled_back(database):
    with pytest.raises(RuntimeError), database.session() as session:
        session.add(
            Prediction(company_name="A", scenario="x", model_version="v", inputs={},
                       predicted_gain_pct=1, estimated_listing_price=1, category="Low Gain",
                       low_pct=0, high_pct=2)
        )
        session.flush()
        raise RuntimeError("stop")
    assert count(database, Prediction) == 0


def test_provider_urls_get_the_right_driver():
    assert normalise_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalise_url("sqlite:///x.db") == "sqlite:///x.db"


def test_schema_file_is_up_to_date():
    path = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
    assert path.read_text(encoding="utf-8") == render()
    assert len(Base.metadata.tables) == 6
