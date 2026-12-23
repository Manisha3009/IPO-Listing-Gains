"""Export the trained model and the display data for the built-in API of the dashboard.

The dashboard can run on Vercel without a Python server. This script writes everything it
needs to ``frontend/lib/server/data``: PyTorch weights as plain numbers, preprocessing
settings, metrics, validation rules and the historical records shown on the pages.

Usage (after prepare_data.py and train_model.py):
    python scripts/export_vercel.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.schemas.ipo_schema import IpoOut  # noqa: E402
from backend.services.model_service import training_curves  # noqa: E402
from backend.services.prediction_service import (  # noqa: E402
    DISCLAIMER,
    POST_ONLY,
    category_ranges,
)
from database.seed import frame_to_records  # noqa: E402
from src.config import (  # noqa: E402
    CATEGORIES,
    CATEGORY_BOUNDS,
    IPO_TYPES,
    REAL_DATASET,
    ROOT,
    SCENARIO_B,
    SCENARIOS,
    SECTORS,
    SENTIMENTS,
    SYNTHETIC_DATASET,
)
from src.data import validation as rules  # noqa: E402
from src.data.ingestion import load_dataset  # noqa: E402
from src.features.feature_engineering import SIZE_BOUNDS_CR, SIZE_LABELS  # noqa: E402
from src.inference.predict import ModelRegistry, prepare_input  # noqa: E402

OUTPUT = ROOT / "frontend" / "lib" / "server" / "data"
PUBLIC = ROOT / "frontend" / "public"


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False, default=str)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def network_weights(registry: ModelRegistry, scenario: str) -> list[dict]:
    """Read each ensemble member's state_dict as nested lists."""
    path = registry.artifact_dir / registry.version / scenario / "model.pt"
    states = torch.load(path, map_location="cpu", weights_only=True)
    members = []
    for state in states:
        blocks = []
        index = 0
        while f"trunk.{index}.weight" in state:  # Linear, BatchNorm, ReLU, Dropout
            blocks.append(
                {
                    "weight": state[f"trunk.{index}.weight"].tolist(),
                    "bias": state[f"trunk.{index}.bias"].tolist(),
                    "gamma": state[f"trunk.{index + 1}.weight"].tolist(),
                    "beta": state[f"trunk.{index + 1}.bias"].tolist(),
                    "mean": state[f"trunk.{index + 1}.running_mean"].tolist(),
                    "variance": state[f"trunk.{index + 1}.running_var"].tolist(),
                }
            )
            index += 4
        members.append(
            {
                "blocks": blocks,
                "gain": {
                    "weight": state["regression_head.output.weight"][0].tolist(),
                    "bias": float(state["regression_head.output.bias"][0]),
                },
                "sigma": {
                    "weight": state["classification_head.sigma_layer.weight"][0].tolist(),
                    "bias": float(state["classification_head.sigma_layer.bias"][0]),
                },
            }
        )
    return members


def model_payload(registry: ModelRegistry) -> dict:
    scenarios = {}
    for scenario in SCENARIOS:
        predictor = registry.get(scenario)
        fitted = predictor.model
        pre = fitted.preprocessor
        scenarios[scenario] = {
            "scale": fitted.scale,
            "interval_factor": predictor.interval_factor,
            "interval_level": predictor.interval_level,
            "anchor": fitted.anchor.to_dict(),
            "preprocessor": {
                "numeric": pre.numeric, "lower": pre.lower, "upper": pre.upper,
                "medians": pre.medians, "means": pre.means, "scales": pre.scales,
                "indicators": pre.indicators, "sectors": pre.categories["sector"],
            },
            "context": predictor.context,
            "unused_inputs": predictor.unused_inputs(),
            "members": network_weights(registry, scenario),
        }
    return {
        "version": registry.version,
        "data_label": registry.manifest["data_label"],
        "categories": list(CATEGORIES),
        "category_bounds": list(CATEGORY_BOUNDS),
        "category_ranges": category_ranges(),
        "disclaimer": DISCLAIMER,
        "post_only": list(POST_ONLY),
        "scenarios": scenarios,
    }


def info_payload(registry: ModelRegistry) -> dict:
    """Same content as GET /api/model/info."""
    manifest = registry.manifest
    scenarios = {}
    for scenario in SCENARIOS:
        predictor = registry.get(scenario)
        pre = predictor.model.preprocessor
        scenarios[scenario] = {
            "features": manifest["features"][scenario],
            "dropped_features": pre.dropped,
            "unused_inputs": predictor.unused_inputs(),
            "network_inputs": len(pre.output_names),
            "anchor": predictor.model.anchor.kind,
            "interval_level": predictor.interval_level,
        }
    keys = ("created_at", "data_label", "dataset_rows", "dataset_fingerprint", "torch_version",
            "config", "summary")
    return {
        "version": registry.version, **{k: manifest[k] for k in keys},
        "category_ranges": category_ranges(), "scenarios": scenarios,
    }


def rules_payload() -> dict:
    return {
        "columns": rules.CANONICAL_COLUMNS,
        "spec_columns": list(rules.SPEC_COLUMNS),
        "required": list(rules.REQUIRED_COLUMNS),
        "dates": list(rules.DATE_COLUMNS),
        "texts": list(rules.TEXT_COLUMNS),
        "booleans": list(rules.BOOL_COLUMNS),
        "numbers": list(rules.NUMERIC_COLUMNS),
        "ranges": {k: list(v) for k, v in rules.HARD_RANGES.items()},
        "aliases": rules.ALIASES,
        "sectors": list(SECTORS),
        "ipo_types": list(IPO_TYPES),
        "sentiments": list(SENTIMENTS),
        "size_bounds": list(SIZE_BOUNDS_CR),
        "size_labels": list(SIZE_LABELS),
    }


def ipo_records() -> list[dict]:
    """Only the fields that the public pages show, numbered like the database."""
    fields = [name for name in IpoOut.model_fields if name != "id"]
    return [
        {"id": number, **{name: record[name] for name in fields}}
        for number, record in enumerate(frame_to_records(load_dataset(REAL_DATASET)), start=1)
    ]


def parity_cases(registry: ModelRegistry, count: int = 150) -> list[dict]:
    """Random inputs with the PyTorch answers. The frontend tests must reproduce them."""
    rng = np.random.default_rng(11)
    cases = []
    for number in range(count):
        scenario = SCENARIO_B if number % 3 else SCENARIOS[0]
        price = float(np.round(np.exp(rng.uniform(1, 9)), 2))
        inputs = {
            "sector": str(rng.choice(SECTORS)),
            "issue_price": price,
            "issue_size_cr": float(np.round(np.exp(rng.uniform(2, 11)), 2)),
            "gmp": None if number % 5 == 1 else float(np.round(price * rng.uniform(-0.3, 1.8), 2)),
            "qib_subscription": float(np.round(np.expm1(rng.uniform(0, 6)), 2)),
            "nii_subscription": float(np.round(np.expm1(rng.uniform(0, 7)), 2)),
            "retail_subscription": float(np.round(np.expm1(rng.uniform(0, 5)), 2)),
            "market_sentiment": str(rng.choice(SENTIMENTS)),
            "market_index_performance": float(np.round(rng.uniform(-15, 15), 2)),
        }
        excludes_anchor = bool(number % 2)
        row = prepare_input({"company_name": "Case", **inputs}, scenario, excludes_anchor)
        result = registry.get(scenario).predict_frame(row).iloc[0]
        cases.append(
            {
                "scenario": scenario, "qib_excludes_anchor": excludes_anchor, "inputs": inputs,
                "expected": {
                    key: result[key] if key == "category" else float(result[key])
                    for key in ("predicted_gain_pct", "low_pct", "high_pct", "category",
                                "starting_estimate_pct")
                },
            }
        )
    return cases


def main() -> None:
    if not REAL_DATASET.exists():
        sys.exit("Run python scripts/prepare_data.py first.")
    registry = ModelRegistry()
    registry.load()
    write(OUTPUT / "model.json", model_payload(registry))
    write(OUTPUT / "info.json", info_payload(registry))
    write(OUTPUT / "rules.json", rules_payload())
    write(OUTPUT / "ipos.json", ipo_records())
    write(
        OUTPUT / "metrics.json",
        {s: {**registry.metrics(s), "training_curves": training_curves(registry, s)}
         for s in SCENARIOS},
    )
    write(ROOT / "frontend" / "tests" / "parity.json", parity_cases(registry))
    PUBLIC.mkdir(exist_ok=True)
    shutil.copyfile(SYNTHETIC_DATASET, PUBLIC / SYNTHETIC_DATASET.name)
    for path in sorted(OUTPUT.glob("*.json")):
        print(f"{path.name:14} {path.stat().st_size / 1024:7.0f} KB")


if __name__ == "__main__":
    main()
