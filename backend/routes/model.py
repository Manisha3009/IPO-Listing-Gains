"""Model metrics, documentation data and protected retraining."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.schemas.ipo_schema import RetrainJob, Scenario
from backend.security import rate_limit, require_admin
from backend.services.model_service import TrainingBusyError, training_curves
from backend.services.prediction_service import category_ranges

router = APIRouter(prefix="/api/model", tags=["Model"])
read_limit = Depends(rate_limit("read_limit_per_minute", "read"))


@router.get("/metrics", dependencies=[read_limit])
def metrics(request: Request, scenario: Scenario = Scenario.post_subscription) -> dict:
    """Hold-out metrics, baselines, importance, walk-forward results and loss curves."""
    registry = request.app.state.registry
    return {
        **registry.metrics(scenario.value),
        "training_curves": training_curves(registry, scenario.value),
    }


@router.get("/info", dependencies=[read_limit])
def info(request: Request) -> dict:
    """Architecture, features, thresholds and training set-up of the active version."""
    registry = request.app.state.registry
    manifest = registry.manifest
    scenarios = {}
    for scenario in Scenario:
        predictor = registry.get(scenario.value)
        preprocessor = predictor.model.preprocessor
        scenarios[scenario.value] = {
            "features": manifest["features"][scenario.value],
            "dropped_features": preprocessor.dropped,
            "unused_inputs": predictor.unused_inputs(),
            "network_inputs": len(preprocessor.output_names),
            "anchor": predictor.model.anchor.kind,
            "interval_level": predictor.interval_level,
        }
    return {
        "version": registry.version,
        "created_at": manifest["created_at"],
        "data_label": manifest["data_label"],
        "dataset_rows": manifest["dataset_rows"],
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "torch_version": manifest["torch_version"],
        "category_ranges": category_ranges(),
        "config": manifest["config"],
        "summary": manifest["summary"],
        "scenarios": scenarios,
    }


@router.post(
    "/retrain",
    response_model=RetrainJob,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_admin)],
)
def retrain(request: Request) -> RetrainJob:
    """Start one background training job. Needs the admin key."""
    try:
        return request.app.state.retrainer.start()
    except TrainingBusyError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error


@router.get("/retrain/{job_id}", response_model=RetrainJob, dependencies=[Depends(require_admin)])
def retrain_status(job_id: str, request: Request) -> RetrainJob:
    job = request.app.state.retrainer.get(job_id)
    if job is None:
        raise HTTPException(404, "Training job not found.")
    return job
