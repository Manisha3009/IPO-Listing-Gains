"""Shared fixtures. Tests train a tiny model on synthetic data and never touch real files."""
from __future__ import annotations

import logging
import os

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from database.connection import Database
from src.config import SYNTHETIC_DATASET, SplitConfig, TrainConfig
from src.data.ingestion import load_dataset
from src.inference.predict import activate_version
from src.training.pipeline import run_training

ADMIN_KEY = "test-admin-key-with-enough-characters"
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)


@pytest.fixture(scope="session")
def synthetic():
    return load_dataset(SYNTHETIC_DATASET)


@pytest.fixture(scope="session")
def tiny_config() -> TrainConfig:
    return TrainConfig(
        hidden_sizes=(16, 8), max_epochs=12, patience=5, ensemble_size=2, min_feature_coverage=30,
        split=SplitConfig(train_end="2024-12-31", val_end="2025-09-30"),
    )


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory, synthetic, tiny_config):
    """A complete model version trained on synthetic data."""
    folder = tmp_path_factory.mktemp("artifacts")
    run_training(synthetic, "vtest", "synthetic", tiny_config, folder)
    activate_version("vtest", folder)
    return folder


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    """Runs on SQLite, and on PostgreSQL too when TEST_DATABASE_URL is set."""
    if request.param == "postgres":
        url = os.getenv("TEST_DATABASE_URL")
        if not url:
            pytest.skip("TEST_DATABASE_URL is not set")
    else:
        url = f"sqlite:///{tmp_path / 'test.db'}"
    db = Database(url)
    from database.models import Base

    Base.metadata.drop_all(db.engine)
    db.create_tables()
    yield db
    Base.metadata.drop_all(db.engine)
    db.dispose()


@pytest.fixture
def settings(tmp_path, trained_dir) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'api.db'}",
        admin_api_key=ADMIN_KEY,
        artifact_dir=str(trained_dir),
        cors_origins="https://example.vercel.app",
        predict_limit_per_minute=1000,
        upload_limit_per_minute=1000,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, seed_path=SYNTHETIC_DATASET)) as test_client:
        yield test_client


@pytest.fixture
def admin_headers() -> dict[str, str]:
    return {"X-API-Key": ADMIN_KEY}


@pytest.fixture
def valid_payload() -> dict:
    return {
        "scenario": "post_subscription",
        "company_name": "Example Industries",
        "sector": "Financial Services",
        "issue_price": 250,
        "issue_size_cr": 900,
        "gmp": 45,
        "qib_subscription": 62.5,
        "nii_subscription": 38.2,
        "retail_subscription": 9.4,
        "market_sentiment": "Neutral",
        "market_index_performance": 1.2,
    }
