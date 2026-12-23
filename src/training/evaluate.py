"""Evaluation: hold-out metrics, baselines, calibration, importance and walk-forward."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import SCENARIO_B, TrainConfig, gain_to_category_index
from src.data.preprocessing import TabularPreprocessor, time_split
from src.features.feature_engineering import (
    ListingHistory,
    build_training_features,
    compress_gain,
    expand_gain,
)
from src.training.metrics import (
    classification_metrics,
    interval_metrics,
    regression_metrics,
)
from src.training.train import FittedModel, fit_model, recency_weights


def to_categories(gains: np.ndarray) -> np.ndarray:
    return np.array([gain_to_category_index(gain) for gain in gains])


# ------------------------------------------------------------------------ calibration
def calibrate_interval(model: FittedModel, features: pd.DataFrame, gains: np.ndarray,
                       level: float) -> float:
    """Split conformal calibration on the validation year.

    Each validation error is divided by the spread the network expected. The chosen
    quantile of these ratios becomes the interval width factor.
    """
    prediction = model.predict(features)
    truth = compress_gain(gains) / model.scale
    ratios = np.sort(np.abs(truth - prediction["level"]) / prediction["sigma"])
    rank = min(math.ceil((len(ratios) + 1) * level), len(ratios))
    return float(ratios[rank - 1])


def interval_bounds(prediction: dict, scale: float, factor: float) -> tuple:
    reach = factor * prediction["sigma"]
    low = expand_gain((prediction["level"] - reach) * scale)
    high = expand_gain((prediction["level"] + reach) * scale)
    return np.maximum(low, -100.0), high


# -------------------------------------------------------------------------- baselines
def baseline_results(
    features: pd.DataFrame, gains: np.ndarray, train: np.ndarray, test: np.ndarray,
    weights: np.ndarray, model: FittedModel, config: TrainConfig,
) -> tuple[dict, dict]:
    """Simpler models trained on the same rows, features and weights as the network."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, RidgeCV

    filled = model.anchor.fill_gmp(features)
    preprocessor = TabularPreprocessor(config.min_feature_coverage).fit(filled[train])
    x_train, x_test = preprocessor.transform(filled[train]), preprocessor.transform(filled[test])
    y_train, y_test = compress_gain(gains[train]), gains[test]
    c_train, c_test = to_categories(gains[train]), to_categories(gains[test])

    forest = RandomForestRegressor(400, min_samples_leaf=5, random_state=config.seed, n_jobs=-1)
    regressors = {
        "Ridge regression": RidgeCV(np.logspace(-1, 4, 20)),
        "Random forest": forest,
    }
    predictions = {"Training median": np.full(test.sum(), np.median(gains[train]))}
    if model.anchor.kind == "gmp":
        anchor = model.anchor.compute(filled[test])
        predictions["GMP anchor alone"] = expand_gain(anchor)
    for name, estimator in regressors.items():
        estimator.fit(x_train, y_train, sample_weight=weights)
        predictions[name] = expand_gain(estimator.predict(x_test))
    regression = {name: regression_metrics(y_test, p) for name, p in predictions.items()}

    majority = np.bincount(c_train, weights=weights).argmax()
    logistic = LogisticRegression(alpha=10.0, max_iter=5000).fit(x_train, c_train, weights)
    trees = RandomForestClassifier(400, min_samples_leaf=5, random_state=config.seed, n_jobs=-1)
    trees.fit(x_train, c_train, sample_weight=weights)
    guesses = {
        "Most common category": np.full(test.sum(), majority),
        "Logistic regression": logistic.predict(x_test),
        "Random forest": trees.predict(x_test),
    }
    if model.anchor.kind == "gmp":
        guesses["GMP anchor alone"] = to_categories(
            predictions["GMP anchor alone"]
        )
    keep = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
    classification = {}
    for name, guess in guesses.items():
        result = classification_metrics(c_test, guess)
        classification[name] = {key: result[key] for key in keep}
    return regression, classification


# ------------------------------------------------------------------ feature importance
IMPORTANCE_GROUPS: dict[str, tuple[str, ...]] = {
    "Grey market premium": ("gmp",),
    "QIB subscription": ("qib_subscription",),
    "NII subscription": ("nii_subscription",),
    "Retail subscription": ("retail_subscription",),
    "All subscription inputs": ("qib_subscription", "nii_subscription", "retail_subscription"),
    "Issue price": ("issue_price", "gmp"),
    "Issue size": ("issue_size_cr",),
    "Sector": ("sector",),
    "Market index and sentiment": (
        "market_index_performance", "market_sentiment",
        "market_index_performance_at_close", "market_sentiment_at_close",
    ),
}


def permutation_importance(
    model: FittedModel, frame: pd.DataFrame, history: ListingHistory, scenario: str,
    repeats: int = 30, seed: int = 0,
) -> list[dict]:
    """Rise in MAE when one raw input is shuffled between IPOs.

    Raw inputs are shuffled, not engineered features, so correlated features built from the
    same input move together. Price and GMP are shuffled as a pair to keep their ratio real.
    """
    rng = np.random.default_rng(seed)
    gains = frame["actual_listing_gain_pct"].to_numpy(dtype=float)

    def mae(data: pd.DataFrame) -> float:
        prediction = model.predict(build_training_features(data, scenario, history))
        return float(np.abs(prediction["gain"] - gains).mean())

    base = mae(frame)
    rows = []
    for label, columns in IMPORTANCE_GROUPS.items():
        if scenario != SCENARIO_B and any("subscription" in c or c == "gmp" for c in columns):
            if label != "Issue price":
                continue
            columns = ("issue_price",)
        changes = []
        for _ in range(repeats):
            shuffled = frame.copy()
            order = rng.permutation(len(frame))
            for column in columns:
                shuffled[column] = frame[column].to_numpy()[order]
            if label == "Grey market premium":
                # Move the ratio, not the rupee amount, to stay realistic across prices.
                ratio = (frame["gmp"] / frame["issue_price"]).to_numpy()[order]
                shuffled["gmp"] = ratio * frame["issue_price"].to_numpy()
            changes.append(mae(shuffled) - base)
        rows.append(
            {"input": label, "mae_increase": float(np.mean(changes)),
             "std": float(np.std(changes))}
        )
    return sorted(rows, key=lambda row: row["mae_increase"], reverse=True)


# ----------------------------------------------------------------------- walk-forward
def walk_forward(
    frame: pd.DataFrame, scenario: str, config: TrainConfig, first_year: int, last_year: int
) -> list[dict]:
    """Retrain for each year on earlier years only and score that year."""
    gains = frame["actual_listing_gain_pct"].to_numpy(dtype=float)
    features = build_training_features(frame, scenario)
    quick = replace(config, ensemble_size=3, min_feature_coverage=40)
    rows = []
    for year in range(first_year, last_year + 1):
        train, val, later = time_split(frame, f"{year - 2}-12-31", f"{year - 1}-12-31")
        test = later & (frame["open_date"].dt.year == year).to_numpy()
        if train.sum() < 100 or val.sum() < 5 or test.sum() < 10:
            continue
        reference = pd.Timestamp(f"{year - 2}-12-31")
        weights = recency_weights(frame["open_date"][train], reference,
                                  config.recency_half_life_years)
        model = fit_model(features[train], gains[train], weights, features[val], gains[val], quick)
        prediction = model.predict(features[test])["gain"]
        network = regression_metrics(gains[test], prediction)
        median = regression_metrics(gains[test], np.full(test.sum(), np.median(gains[train])))
        rows.append(
            {
                "year": year, "ipos": int(test.sum()), "mae": network["mae"], "r2": network["r2"],
                "median_baseline_mae": median["mae"],
                "average_gain": float(gains[test].mean()),
                "gmp_known_in_training": int(frame["gmp"][train].notna().sum()),
            }
        )
    return rows


# -------------------------------------------------------------------- hold-out report
def evaluate_split(
    model: FittedModel, features: pd.DataFrame, frame: pd.DataFrame, mask: np.ndarray,
    factor: float, level: float,
) -> tuple[dict, pd.DataFrame]:
    gains = frame["actual_listing_gain_pct"].to_numpy(dtype=float)[mask]
    prediction = model.predict(features[mask])
    low, high = interval_bounds(prediction, model.scale, factor)
    categories = to_categories(gains)
    guesses = prediction["category"]
    report = {
        "rows": int(mask.sum()),
        "regression": regression_metrics(gains, prediction["gain"]),
        "classification": classification_metrics(categories, guesses),
        "interval": {"target_coverage": level, **interval_metrics(gains, low, high)},
    }
    known = frame["gmp"].notna().to_numpy()[mask]
    if model.anchor.kind == "gmp" and 0 < known.sum() < len(known):
        for label, subset in (("with_gmp", known), ("without_gmp", ~known)):
            report[f"regression_{label}"] = {
                "rows": int(subset.sum()),
                **regression_metrics(gains[subset], prediction["gain"][subset]),
            }
    detail = pd.DataFrame(
        {
            "company_name": frame["company_name"].to_numpy()[mask],
            "listing_date": frame["listing_date"].dt.strftime("%Y-%m-%d").to_numpy()[mask],
            "actual": gains.round(2),
            "predicted": prediction["gain"].round(2),
            "low": np.round(low, 2),
            "high": np.round(high, 2),
        }
    )
    return report, detail
