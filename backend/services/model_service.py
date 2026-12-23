"""Model metadata and background retraining."""
from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import select, update

from backend.schemas.ipo_schema import RetrainJob
from database.connection import Database
from database.models import Ipo, ModelVersion, TrainingHistory, utc_now
from src.config import SCENARIO_B, config_from_dict
from src.data.validation import CANONICAL_COLUMNS, normalise_columns
from src.inference.predict import ModelRegistry, activate_version

logger = logging.getLogger(__name__)
PROMOTION_TOLERANCE = 1.05


class TrainingBusyError(RuntimeError):
    """Another training job is still running."""


def register_active_version(database: Database, registry: ModelRegistry) -> None:
    manifest = registry.manifest
    with database.session() as session:
        session.execute(update(ModelVersion).values(is_active=False))
        record = session.get(ModelVersion, registry.version)
        if record is None:
            record = ModelVersion(version=registry.version)
            session.add(record)
        record.data_label = manifest["data_label"]
        record.dataset_rows = manifest["dataset_rows"]
        record.dataset_fingerprint = manifest["dataset_fingerprint"]
        record.metrics = manifest["summary"]
        record.is_active = True


def training_curves(registry: ModelRegistry, scenario: str) -> list[dict]:
    path = registry.artifact_dir / registry.version / scenario / "history.json"
    members = json.loads(path.read_text(encoding="utf-8"))
    keys = ("epoch", "train_loss", "val_loss")
    return [
        {"member": m["member"], "best_epoch": m["best_epoch"],
         "epochs": [{k: e[k] for k in keys} for e in m["epochs"]]}
        for m in members
    ]


class RetrainService:
    """Runs at most one training job at a time, outside the request cycle."""

    def __init__(self, database: Database, registry: ModelRegistry):
        self.database = database
        self.registry = registry
        self._lock = threading.Lock()

    def start(self) -> RetrainJob:
        if not self._lock.acquire(blocking=False):
            raise TrainingBusyError("A training job is already running.")
        try:
            with self.database.session() as session:
                record = TrainingHistory(status="running")
                session.add(record)
                session.flush()
                job = RetrainJob.model_validate(record)
            threading.Thread(target=self._run, args=(job.id,), daemon=True).start()
        except Exception:
            self._lock.release()
            raise
        return job

    def get(self, job_id: str) -> RetrainJob | None:
        with self.database.session() as session:
            record = session.get(TrainingHistory, job_id)
            return RetrainJob.model_validate(record) if record else None

    def _load_frame(self) -> pd.DataFrame:
        columns = [getattr(Ipo, name) for name in CANONICAL_COLUMNS]
        with self.database.session() as session:
            rows = session.execute(select(*columns)).all()
        frame = normalise_columns(pd.DataFrame(rows, columns=CANONICAL_COLUMNS))
        real = frame[~frame["is_synthetic"]]
        return real if len(real) else frame

    def _run(self, job_id: str) -> None:
        from src.training.pipeline import run_training  # loads scikit-learn only when needed

        changes: dict = {}
        try:
            frame = self._load_frame()
            label = "synthetic" if frame["is_synthetic"].all() else "real"
            version = datetime.now(UTC).strftime("v%Y%m%d%H%M%S")
            config = config_from_dict(self.registry.manifest["config"])
            summary = run_training(frame, version, label, config, self.registry.artifact_dir)
            promoted, message = self._promote_if_better(version, label, summary)
            changes = {"status": "succeeded", "model_version": version, "metrics": summary,
                       "promoted": promoted, "message": message}
        except ValueError as error:
            changes = {"status": "failed", "message": str(error)}
        except Exception:
            logger.exception("training job %s failed", job_id)
            changes = {"status": "failed", "message": "Training failed. See the server log."}
        finally:
            try:
                with self.database.session() as session:
                    record = session.get(TrainingHistory, job_id)
                    for key, value in {**changes, "finished_at": utc_now()}.items():
                        setattr(record, key, value)
            finally:
                self._lock.release()

    def _promote_if_better(self, version: str, label: str, summary: dict) -> tuple[bool, str]:
        """Keep the current model unless the new one is about as good on validation."""
        current = self.registry.manifest
        new_mae = summary[SCENARIO_B]["validation_mae"]
        old_mae = current["summary"][SCENARIO_B]["validation_mae"]
        if current["data_label"] == "real" and label != "real":
            return False, "Kept the current model, because the new one saw synthetic data only."
        if new_mae > old_mae * PROMOTION_TOLERANCE:
            return False, f"Kept the current model: validation MAE {new_mae:.2f} vs {old_mae:.2f}."
        self.registry.load(version)
        activate_version(version, self.registry.artifact_dir)
        register_active_version(self.database, self.registry)
        return True, f"Promoted: validation MAE {new_mae:.2f} vs {old_mae:.2f}."
