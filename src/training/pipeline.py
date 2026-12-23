"""End-to-end training run used by the script and by the protected API endpoint."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import ARTIFACT_DIR, CATEGORIES, CATEGORY_BOUNDS, SCENARIOS, TrainConfig
from src.data.preprocessing import time_split
from src.features.feature_engineering import ListingHistory, build_training_features, specs_for
from src.inference.predict import save_scenario, write_manifest
from src.models.model import count_parameters
from src.training.evaluate import (
    baseline_results,
    calibrate_interval,
    evaluate_split,
    permutation_importance,
    walk_forward,
)
from src.training.train import fit_model, recency_weights

logger = logging.getLogger(__name__)
MIN_ROWS = {"train": 80, "validation": 15, "test": 15}


def _describe(frame: pd.DataFrame, mask: np.ndarray) -> dict:
    part = frame[mask]
    return {
        "rows": int(mask.sum()),
        "first_open_date": str(part["open_date"].min().date()),
        "last_open_date": str(part["open_date"].max().date()),
        "average_gain": round(float(part["actual_listing_gain_pct"].mean()), 2),
        "median_gain": round(float(part["actual_listing_gain_pct"].median()), 2),
        "rows_with_gmp": int(part["gmp"].notna().sum()),
    }


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    columns = ["company_name", "listing_date", "issue_price", "actual_listing_price"]
    return hashlib.sha256(frame[columns].to_csv(index=False).encode()).hexdigest()[:16]


def run_training(
    frame: pd.DataFrame, version: str, data_label: str, config: TrainConfig | None = None,
    artifact_dir: Path = ARTIFACT_DIR, walk_forward_years: tuple[int, int] | None = None,
) -> dict:
    """Train both scenarios, evaluate them and write a complete model version."""
    config = config or TrainConfig()
    frame = frame.dropna(subset=["actual_listing_gain_pct", "listing_date"]).copy()
    frame["open_date"] = frame["open_date"].fillna(frame["listing_date"] - pd.Timedelta(days=10))
    frame = frame.sort_values(["open_date", "company_name"]).reset_index(drop=True)
    gains = frame["actual_listing_gain_pct"].to_numpy(dtype=float)
    train, val, test = time_split(frame, config.split.train_end, config.split.val_end)
    for name, mask in (("train", train), ("validation", val), ("test", test)):
        if mask.sum() < MIN_ROWS[name]:
            raise ValueError(
                f"The {name} period has {int(mask.sum())} IPOs, at least {MIN_ROWS[name]} needed."
            )

    history = ListingHistory.from_frame(frame)
    context = history.snapshot()
    version_dir = artifact_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    reference = pd.Timestamp(config.split.train_end)
    weights = recency_weights(frame["open_date"][train], reference, config.recency_half_life_years)

    for scenario in SCENARIOS:
        logger.info("training %s on %d IPOs", scenario, int(train.sum()))
        features = build_training_features(frame, scenario, history)
        fitted = fit_model(features[train], gains[train], weights, features[val], gains[val],
                           config)
        factor = calibrate_interval(fitted, features[val], gains[val], config.interval_level)
        level = config.interval_level
        test_report, detail = evaluate_split(fitted, features, frame, test, factor, level)
        val_report, _ = evaluate_split(fitted, features, frame, val, factor, level)
        baselines, classifiers = baseline_results(
            features, gains, train, test, weights, fitted, config
        )
        metrics = {
            "version": version,
            "scenario": scenario,
            "data_label": data_label,
            "split": {
                "train": _describe(frame, train),
                "validation": _describe(frame, val),
                "test": _describe(frame, test),
            },
            "test": test_report,
            "validation": val_report,
            "baselines": {"regression": baselines, "classification": classifiers},
            "permutation_importance": permutation_importance(
                fitted, frame[test].reset_index(drop=True), history, scenario
            ),
            "walk_forward": (
                walk_forward(frame, scenario, config, *walk_forward_years)
                if walk_forward_years else []
            ),
            "test_predictions": detail.to_dict("records"),
        }
        folder = version_dir / scenario
        save_scenario(folder, fitted, config, context, factor, version, scenario, data_label)
        (folder / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        histories = [
            {"member": i + 1, "seed": config.seed + i, "best_epoch": r.best_epoch,
             "best_val_loss": round(r.best_val_loss, 5), "epochs": r.history}
            for i, r in enumerate(fitted.results)
        ]
        (folder / "history.json").write_text(json.dumps(histories), encoding="utf-8")
        summary[scenario] = {
            "test_mae": test_report["regression"]["mae"],
            "test_rmse": test_report["regression"]["rmse"],
            "test_r2": test_report["regression"]["r2"],
            "test_accuracy": test_report["classification"]["accuracy"],
            "test_f1_macro": test_report["classification"]["f1_macro"],
            "interval_coverage": test_report["interval"]["coverage"],
            "validation_mae": val_report["regression"]["mae"],
            "parameters_per_network": count_parameters(fitted.members[0]),
            "inputs_after_encoding": len(fitted.preprocessor.output_names),
        }

    write_manifest(
        version_dir,
        {
            "version": version,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "data_label": data_label,
            "dataset_rows": len(frame),
            "dataset_fingerprint": dataset_fingerprint(frame),
            "torch_version": torch.__version__,
            "categories": list(CATEGORIES),
            "category_bounds": list(CATEGORY_BOUNDS),
            "config": config.to_dict(),
            "features": {s: [spec.to_dict() for spec in specs_for(s)] for s in SCENARIOS},
            "summary": summary,
        },
    )
    return summary
