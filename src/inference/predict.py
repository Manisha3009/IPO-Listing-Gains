"""Model bundle: save, verify, load and use trained models.

A model version is a folder with one sub-folder per scenario. ``manifest.json`` holds the
SHA-256 of every file, and nothing is loaded if a checksum does not match.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import (
    ARTIFACT_DIR,
    CATEGORIES,
    SCENARIO_B,
    SCENARIOS,
    TrainConfig,
    config_from_dict,
)
from src.data.preprocessing import TabularPreprocessor
from src.data.validation import normalise_columns
from src.features.feature_engineering import (
    build_inference_features,
    qib_including_anchor,
    specs_for,
)
from src.models.anchor import GainAnchor
from src.training.train import FittedModel, build_member

ACTIVE_FILE = "active.json"


class ArtifactError(RuntimeError):
    """A model artifact is missing, damaged or incompatible."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- saving
def save_scenario(
    folder: Path, fitted: FittedModel, config: TrainConfig, context: dict,
    interval_factor: float, version: str, scenario: str, data_label: str,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    torch.save([r.state_dict for r in fitted.results], folder / "model.pt")
    bundle = {
        "version": version,
        "scenario": scenario,
        "data_label": data_label,
        "config": config.to_dict(),
        "n_features": len(fitted.preprocessor.output_names),
        "scale": fitted.scale,
        "interval_factor": interval_factor,
        "anchor": fitted.anchor.to_dict(),
        "preprocessor": fitted.preprocessor.to_dict(),
        "context": context,
    }
    (folder / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")


def write_manifest(version_dir: Path, metadata: dict) -> None:
    files = {
        str(p.relative_to(version_dir).as_posix()): _sha256(p)
        for p in sorted(version_dir.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    payload = {**metadata, "files": files}
    (version_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def activate_version(version: str, artifact_dir: Path = ARTIFACT_DIR) -> None:
    """Point the API to a version. The file is replaced in one step."""
    temporary = artifact_dir / f"{ACTIVE_FILE}.tmp"
    temporary.write_text(json.dumps({"version": version}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(artifact_dir / ACTIVE_FILE)


def active_version(artifact_dir: Path = ARTIFACT_DIR) -> str:
    path = artifact_dir / ACTIVE_FILE
    if not path.exists():
        raise ArtifactError("No active model. Run: python scripts/train_model.py")
    return json.loads(path.read_text(encoding="utf-8"))["version"]


def verify_manifest(version_dir: Path) -> dict:
    path = version_dir / "manifest.json"
    if not path.exists():
        raise ArtifactError(f"Missing manifest in {version_dir.name}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        file = version_dir / name
        if not file.exists() or _sha256(file) != expected:
            raise ArtifactError(f"Model file '{name}' is missing or was changed")
    return manifest


# ------------------------------------------------------------------------- prediction
@dataclass
class ScenarioPredictor:
    scenario: str
    version: str
    data_label: str
    model: FittedModel
    interval_factor: float
    interval_level: float
    context: dict

    @classmethod
    def load(cls, folder: Path) -> ScenarioPredictor:
        bundle = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
        config = config_from_dict(bundle["config"])
        # weights_only stops torch from running any code hidden in the file.
        states = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        fitted = FittedModel(
            preprocessor=TabularPreprocessor.from_dict(bundle["preprocessor"]),
            anchor=GainAnchor(**bundle["anchor"]),
            scale=bundle["scale"],
            members=[build_member(bundle["n_features"], config, state) for state in states],
        )
        if len(fitted.preprocessor.output_names) != bundle["n_features"]:
            raise ArtifactError("The preprocessor does not match the network input size")
        return cls(
            scenario=bundle["scenario"], version=bundle["version"],
            data_label=bundle["data_label"], model=fitted,
            interval_factor=bundle["interval_factor"], interval_level=config.interval_level,
            context=bundle["context"],
        )

    def unused_inputs(self) -> dict[str, str]:
        """Raw inputs that no feature uses, because training had no data for them."""
        dropped = self.model.preprocessor.dropped
        reasons: dict[str, str] = {}
        used: set[str] = set()
        for spec in specs_for(self.scenario):
            for column in spec.inputs:
                if spec.name in dropped:
                    reasons.setdefault(column, dropped[spec.name])
                else:
                    used.add(column)
        return {column: why for column, why in reasons.items() if column not in used}

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Forecast one row per IPO. QIB must already be on the training basis."""
        from src.training.evaluate import interval_bounds

        table = normalise_columns(frame)
        features = build_inference_features(table, self.scenario, self.context)
        result = self.model.predict(features)
        low, high = interval_bounds(result, self.model.scale, self.interval_factor)
        price = table["issue_price"].to_numpy(dtype=float)
        gain = result["gain"]
        return pd.DataFrame(
            {
                "predicted_gain_pct": gain,
                "estimated_listing_price": price * (1 + gain / 100),
                "category": [CATEGORIES[i] for i in result["category"]],
                "low_pct": low,
                "high_pct": high,
                "low_price": price * (1 + low / 100),
                "high_price": price * (1 + high / 100),
                "starting_estimate_pct": result["anchor_gain"],
                "ensemble_spread_pct": result["member_spread"],
            },
            index=frame.index,
        )


class ModelRegistry:
    """Thread-safe access to the active model version."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        self.artifact_dir = artifact_dir
        self._lock = threading.Lock()
        self._predictors: dict[str, ScenarioPredictor] = {}
        self._metrics: dict[str, dict] = {}
        self.version: str | None = None
        self.manifest: dict = {}

    def load(self, version: str | None = None) -> None:
        version = version or active_version(self.artifact_dir)
        version_dir = self.artifact_dir / version
        manifest = verify_manifest(version_dir)
        predictors = {s: ScenarioPredictor.load(version_dir / s) for s in SCENARIOS}
        metrics = {
            s: json.loads((version_dir / s / "metrics.json").read_text(encoding="utf-8"))
            for s in SCENARIOS
        }
        with self._lock:
            self._predictors, self._metrics = predictors, metrics
            self.version, self.manifest = version, manifest

    @property
    def is_loaded(self) -> bool:
        return bool(self._predictors)

    def get(self, scenario: str) -> ScenarioPredictor:
        with self._lock:
            if scenario not in self._predictors:
                raise ArtifactError("The model is not loaded")
            return self._predictors[scenario]

    def metrics(self, scenario: str) -> dict:
        with self._lock:
            if scenario not in self._metrics:
                raise ArtifactError("The model is not loaded")
            return self._metrics[scenario]


def prepare_input(values: dict, scenario: str, qib_excludes_anchor: bool = True) -> pd.DataFrame:
    """Turn one user form into a model row, dropping inputs the scenario must not see."""
    row = dict(values)
    if scenario == SCENARIO_B:
        if qib_excludes_anchor and row.get("qib_subscription") is not None:
            row["qib_subscription"] = qib_including_anchor(row["qib_subscription"])
    else:
        for column in ("gmp", "qib_subscription", "nii_subscription", "retail_subscription"):
            row[column] = np.nan
    return pd.DataFrame([row])
