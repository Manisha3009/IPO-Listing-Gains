"""Validation, cleaning, the preprocessor and the time split."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import TabularPreprocessor, time_split
from src.data.validation import (
    CANONICAL_COLUMNS,
    SPEC_COLUMNS,
    clean_dataset,
    detect_outliers,
    normalise_columns,
)


@pytest.fixture
def raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "IPO Name": ["Alpha", "Alpha", "Beta", "Gamma", "Delta"],
            "Issue Price": ["1,250", "1,250", "100", "-5", "80"],
            "Issue Size": [500, 500, 300, 200, 100],
            "QIB": ["12.5x", "12.5x", "9999999", "3", "4"],
            "Sector": ["financial services", "financial services", "Space Travel", "", None],
            "Listing Date": ["2024-05-10", "2024-05-10", "15/06/2024", "2024-07-01", "bad"],
            "Listing Price": [1500, 1500, 90, 60, 88],
            "Listing Gain": [20, 20, 55, 0, 10],
        }
    )


def test_cleaning_applies_every_rule(raw):
    cleaned, report = clean_dataset(raw)
    assert cleaned["company_name"].tolist() == ["Alpha", "Beta"]
    assert report.duplicate_rows == 1
    assert cleaned.loc[0, "issue_price"] == 1250
    assert cleaned.loc[0, "qib_subscription"] == 12.5
    assert cleaned.loc[0, "sector"] == "Financial Services"
    assert np.isnan(cleaned.loc[1, "qib_subscription"])  # impossible value is blanked
    assert cleaned.loc[1, "sector"] is None
    assert cleaned.loc[1, "listing_date"] == pd.Timestamp("2024-06-15")
    assert cleaned.loc[1, "actual_listing_gain_pct"] == pytest.approx(-10)  # 55 was wrong
    problems = {(i["column"], i["row"]) for i in report.issues}
    assert {("issue_price", 4), ("listing_date", 5), ("sector", 3)} <= problems


def test_missing_required_column_is_reported(raw):
    cleaned, report = clean_dataset(raw.drop(columns="Issue Price"))
    assert not report.is_valid
    assert report.missing_required_columns == ["issue_price"]
    assert cleaned.empty


def test_inputs_recorded_after_listing_are_removed(synthetic):
    leaky = synthetic.head(3).copy()
    leaky.loc[0, "gmp_as_of"] = leaky.loc[0, "listing_date"]
    leaky.loc[1, "subscription_as_of"] = leaky.loc[1, "listing_date"] + pd.Timedelta(days=1)
    cleaned, _ = clean_dataset(leaky)
    assert np.isnan(cleaned.loc[0, "gmp"])
    assert np.isnan(cleaned.loc[1, "qib_subscription"])
    assert cleaned.loc[2, ["gmp", "qib_subscription"]].notna().all()


def test_schema_has_the_23_specified_columns():
    assert len(SPEC_COLUMNS) == 23
    assert set(SPEC_COLUMNS) <= set(CANONICAL_COLUMNS)
    assert set(CANONICAL_COLUMNS) <= set(normalise_columns(pd.DataFrame({"a": [1]})).columns)


def test_outlier_detection():
    values = pd.Series([10.0, 11, 9, 10, 12, 11, 10, 9, 10, 500])
    assert detect_outliers(values).tolist() == [False] * 9 + [True]
    assert not detect_outliers(pd.Series([1.0, 900])).any()  # too few rows to judge


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(5, 3, (200, 3)), columns=["a", "b", "c"])
    frame.loc[:59, "b"] = np.nan
    frame["empty"] = np.nan
    frame["constant"] = 1.0
    frame["sector"] = rng.choice(["X", "Y", "Z"], 200)
    return frame


def test_matches_the_scikit_learn_pipeline(table):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    ours = TabularPreprocessor(min_coverage=30).fit_transform(table)
    numeric = table[["a", "b", "c"]]
    capped = numeric.clip(numeric.quantile(0.01), numeric.quantile(0.99), axis=1)
    imputed = SimpleImputer(strategy="median").fit_transform(capped)
    expected = np.hstack(
        [
            StandardScaler().fit_transform(imputed),
            table[["b"]].isna().to_numpy(float),
            OneHotEncoder(sparse_output=False).fit_transform(table[["sector"]]),
        ]
    )
    np.testing.assert_allclose(ours, expected, atol=1e-5)


def test_unusable_features_are_dropped_with_a_reason(table):
    fitted = TabularPreprocessor(min_coverage=30).fit(table)
    assert set(fitted.dropped) == {"empty", "constant"}
    assert "0 training values" in fitted.dropped["empty"]


def test_saved_configuration_gives_identical_output(table, tmp_path):
    fitted = TabularPreprocessor(min_coverage=30).fit(table)
    fitted.save(tmp_path / "p.json")
    json.loads((tmp_path / "p.json").read_text())
    loaded = TabularPreprocessor.load(tmp_path / "p.json")
    np.testing.assert_array_equal(fitted.transform(table), loaded.transform(table))


def test_statistics_come_from_training_rows_only(table):
    changed = table.copy()
    changed.loc[150:, "a"] = 1e6
    first = TabularPreprocessor(30).fit(table.iloc[:150]).to_dict()
    second = TabularPreprocessor(30).fit(changed.iloc[:150]).to_dict()
    assert first == second


def test_unknown_sector_and_missing_values_are_handled(table):
    fitted = TabularPreprocessor(min_coverage=30).fit(table)
    row = pd.DataFrame([{"a": np.nan, "b": np.nan, "c": 1.0, "sector": "New"}])
    output = fitted.transform(row)
    assert np.isfinite(output).all()
    assert output[0, -3:].sum() == 0


def test_time_split_is_ordered_and_waits_for_the_label(synthetic):
    train, val, test = time_split(synthetic, "2024-06-30", "2025-06-30")
    assert not (train & val).any() and not (val & test).any()
    assert synthetic["listing_date"][train].max() <= pd.Timestamp("2024-06-30")
    assert synthetic["open_date"][train].max() < synthetic["open_date"][val].min()
    assert synthetic["open_date"][val].max() < synthetic["open_date"][test].min()
