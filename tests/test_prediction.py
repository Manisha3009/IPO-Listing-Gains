"""Prediction engine with the committed model and the tiny synthetic model."""
from __future__ import annotations

import numpy as np
import pytest

from src.config import ARTIFACT_DIR, SCENARIO_A, SCENARIO_B, gain_to_category
from src.inference.predict import ModelRegistry, prepare_input

ROW = {
    "company_name": "Example", "sector": "Real Estate", "ipo_type": "Mainboard",
    "issue_price": 250.0, "issue_size_cr": 900.0, "gmp": 45.0, "qib_subscription": 60.0,
    "nii_subscription": 38.0, "retail_subscription": 9.0, "market_sentiment": "Neutral",
    "market_index_performance": 1.0,
}


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    loaded = ModelRegistry(ARTIFACT_DIR)
    loaded.load()
    return loaded


def predict(registry, scenario=SCENARIO_B, **changes):
    row = prepare_input({**ROW, **changes}, scenario)
    return registry.get(scenario).predict_frame(row).iloc[0]


def test_price_formula_category_and_interval_are_consistent(registry):
    result = predict(registry)
    gain = result["predicted_gain_pct"]
    assert result["estimated_listing_price"] == pytest.approx(250 * (1 + gain / 100))
    assert result["category"] == gain_to_category(gain)
    assert result["low_pct"] < gain < result["high_pct"]
    assert result["low_pct"] >= -100


def test_prediction_is_deterministic(registry):
    assert predict(registry).equals(predict(registry))


def test_higher_gmp_raises_the_forecast(registry):
    gains = [predict(registry, gmp=g)["predicted_gain_pct"] for g in (-20, 0, 40, 120)]
    assert gains == sorted(gains)


def test_missing_gmp_still_gives_a_finite_forecast(registry):
    result = predict(registry, gmp=None)
    assert np.isfinite(result["predicted_gain_pct"])


def test_pre_subscription_forecast_ignores_later_information(registry):
    base = predict(registry, SCENARIO_A)
    changed = predict(registry, SCENARIO_A, gmp=500.0, qib_subscription=300.0)
    assert base["predicted_gain_pct"] == changed["predicted_gain_pct"]


def test_extreme_inputs_stay_finite(registry):
    result = predict(
        registry, gmp=40_000.0, qib_subscription=2_000.0, nii_subscription=5_000.0,
        issue_size_cr=100_000.0, issue_price=1.0,
    )
    assert np.isfinite(result[["predicted_gain_pct", "low_pct", "high_pct"]].astype(float)).all()


def test_unused_inputs_are_listed(registry):
    unused = registry.get(SCENARIO_B).unused_inputs()
    assert {"pe_ratio", "revenue_growth", "profit_growth", "debt_to_equity"} <= set(unused)


def test_features_with_data_are_used_automatically(trained_dir):
    """The synthetic set fills P/E and growth, so the same code trains on them."""
    tiny = ModelRegistry(trained_dir)
    tiny.load()
    assert tiny.get(SCENARIO_B).unused_inputs() == {}
