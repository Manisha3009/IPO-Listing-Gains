"""Feature formulas and protection against data leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import SCENARIO_A, SCENARIO_B, SCENARIOS, gain_to_category
from src.features.feature_engineering import (
    ListingHistory,
    build_inference_features,
    build_training_features,
    compress_gain,
    expand_gain,
    issue_size_category,
    qib_including_anchor,
    specs_for,
)


@pytest.mark.parametrize(
    ("gain", "category"),
    [(-0.01, "Potential Loss"), (0, "Low Gain"), (9.99, "Low Gain"), (10, "Moderate Gain"),
     (24.99, "Moderate Gain"), (25, "Strong Gain")],
)
def test_category_boundaries(gain, category):
    assert gain_to_category(gain) == category


def test_formulas(synthetic):
    row = synthetic.head(1).copy()
    row[["issue_price", "gmp", "qib_subscription", "nii_subscription", "retail_subscription"]] = [
        200.0, 50.0, 9.0, 3.0, 1.0,
    ]
    out = build_training_features(row, SCENARIO_B, ListingHistory.from_frame(synthetic)).iloc[0]
    assert out["gmp_score"] == pytest.approx(np.arcsinh(25 / 20))
    assert out["gmp_available"] == 1
    expected = 0.5 * np.log(10) + 0.15 * np.log(4) + 0.35 * np.log(2)
    assert out["subscription_demand_score"] == pytest.approx(expected)
    assert out["institutional_demand_score"] == pytest.approx(
        (0.5 * np.log(10) + 0.15 * np.log(4)) / 0.65
    )


def test_gain_compression_is_reversible():
    values = np.array([-60.0, -5, 0, 12, 250])
    np.testing.assert_allclose(expand_gain(compress_gain(values)), values)


def test_anchor_conversion_matches_nse_records():
    # Published NSE figures for Bharat Coking Coal (2026): 309.69 without and 124.54 with anchors.
    assert qib_including_anchor(309.685) == pytest.approx(124.54, rel=0.005)


def test_scenario_a_has_no_subscription_or_gmp_features():
    names = {spec.name for spec in specs_for(SCENARIO_A)}
    inputs = {column for spec in specs_for(SCENARIO_A) for column in spec.inputs}
    assert not any("gmp" in n or "demand" in n for n in names)
    assert not any("subscription" in c or c == "gmp" for c in inputs)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_no_feature_reads_the_outcome(synthetic, scenario):
    """Changing a row's own result must not change its own features."""
    base = build_training_features(synthetic, scenario)
    row = 120
    changed = synthetic.copy()
    changed.loc[row, ["actual_listing_price", "actual_listing_gain_pct", "listing_close_price"]] = [
        1.0, -99.0, 1.0,
    ]
    after = build_training_features(changed, scenario)
    pd.testing.assert_series_equal(base.loc[row], after.loc[row])


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_later_listings_do_not_change_earlier_features(synthetic, scenario):
    cutoff = synthetic["open_date"].iloc[150]
    past = synthetic[synthetic["listing_date"] < cutoff]
    everything = build_training_features(synthetic, scenario).loc[past.index]
    only_past = build_training_features(past, scenario)
    pd.testing.assert_frame_equal(everything, only_past)


def test_scenario_a_ignores_gmp_and_subscription_values(synthetic):
    changed = synthetic.copy()
    changed[["gmp", "qib_subscription", "nii_subscription", "retail_subscription"]] = 999.0
    pd.testing.assert_frame_equal(
        build_training_features(synthetic, SCENARIO_A), build_training_features(changed, SCENARIO_A)
    )


def test_history_uses_strictly_earlier_listings():
    history = ListingHistory(
        np.array(["2024-01-01", "2024-01-10"], dtype="datetime64[D]"),
        np.array(["X", "X"], dtype=object), np.array([10.0, 90.0]),
    )
    assert np.isnan(history.recent_gain("2024-01-01"))
    assert history.recent_gain("2024-01-10") == pytest.approx(10)
    assert history.recent_gain("2024-01-11") > 10


def test_training_and_inference_formulas_agree(synthetic):
    history = ListingHistory.from_frame(synthetic)
    context = history.snapshot()
    row = synthetic.tail(1)
    inference = build_inference_features(row, SCENARIO_B, context)
    training = build_training_features(row, SCENARIO_B, history)
    shared = [c for c in inference.columns if c not in ("recent_ipo_gain", "sector_recent_gain")]
    pd.testing.assert_frame_equal(inference[shared], training[shared])


def test_issue_size_buckets():
    buckets = issue_size_category(pd.Series([249.9, 250, 4999, 5000])).astype(str).tolist()
    assert [b.split()[0] for b in buckets] == ["Small", "Mid", "Large", "Mega"]
