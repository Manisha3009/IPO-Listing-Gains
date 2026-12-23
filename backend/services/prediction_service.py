"""Prediction workflow: checks, forecast, response and history."""
from __future__ import annotations

import logging

import numpy as np
from sqlalchemy.exc import SQLAlchemyError

from backend.schemas.ipo_schema import (
    IgnoredInput,
    IntervalOut,
    PredictionRequest,
    PredictionResponse,
    ValidationStatus,
)
from database.connection import Database
from database.models import Prediction, new_id
from src.config import CATEGORIES, CATEGORY_BOUNDS, SCENARIO_A, SCENARIO_B
from src.data.validation import readable
from src.features.feature_engineering import expand_gain
from src.inference.predict import ModelRegistry, ScenarioPredictor, prepare_input

logger = logging.getLogger(__name__)

POST_ONLY = ("gmp", "qib_subscription", "nii_subscription", "retail_subscription")
DISCLAIMER = (
    "Educational forecast from historical data. It is not investment advice and cannot "
    "account for allotment odds, news or sudden market moves."
)


def category_ranges() -> dict[str, str]:
    low, mid, high = (f"{b:g}%" for b in CATEGORY_BOUNDS)
    return dict(
        zip(
            CATEGORIES,
            (f"below {low}", f"{low} to under {mid}", f"{mid} to under {high}", f"{high} or more"),
            strict=True,
        )
    )


def review_inputs(request: PredictionRequest, predictor: ScenarioPredictor) -> ValidationStatus:
    """List inputs the model does not use and values unlike the training data."""
    warnings: list[str] = []
    ignored: list[IgnoredInput] = []
    values = request.model_dump()

    if request.scenario == SCENARIO_A:
        for name in POST_ONLY:
            if values[name] is not None:
                ignored.append(
                    IgnoredInput(field=name, reason="not known before subscription opens")
                )
        warnings.append(
            "Before subscription opens, this model did no better on 2026 IPOs than always "
            "guessing the historical median. Treat the result as a rough base rate."
            if predictor.data_label == "real" else
            "Pre-subscription forecasts carry very little information."
        )
    elif request.gmp is None:
        warnings.append(
            "No GMP was given, so its level was estimated from subscription demand. "
            "Forecasts without a GMP have been clearly less accurate."
        )

    for name, reason in predictor.unused_inputs().items():
        if values.get(name) is not None and name not in POST_ONLY:
            ignored.append(
                IgnoredInput(field=name, reason=f"no reliable training data ({reason})")
            )

    if request.ipo_type == "SME":
        warnings.append("The model was trained on mainboard IPOs only. SME results are untested.")

    bounds = _raw_bounds(predictor)
    checks = {
        "issue_price": ("Issue price", request.issue_price),
        "issue_size_cr": ("Issue size", request.issue_size_cr),
    }
    if request.scenario == SCENARIO_B and request.gmp is not None:
        checks["gmp_pct"] = ("GMP as % of issue price", 100 * request.gmp / request.issue_price)
    for key, (label, value) in checks.items():
        low, high = bounds.get(key, (-np.inf, np.inf))
        if not low <= value <= high:
            warnings.append(
                f"{label} of {readable(value)} is outside the usual training range "
                f"({readable(low)} to {readable(high)}), so the forecast is less reliable."
            )
    status = "valid_with_warnings" if warnings or ignored else "valid"
    return ValidationStatus(status=status, warnings=warnings, ignored_inputs=ignored)


def _raw_bounds(predictor: ScenarioPredictor) -> dict[str, tuple[float, float]]:
    """Convert the stored 1% and 99% feature limits back to raw units."""
    pre = predictor.model.preprocessor
    limits = dict(zip(pre.numeric, zip(pre.lower, pre.upper, strict=True), strict=True))
    result = {}
    for feature, key, inverse in (
        ("log_issue_price", "issue_price", np.exp),
        ("log_issue_size", "issue_size_cr", np.exp),
        ("gmp_score", "gmp_pct", expand_gain),
    ):
        if feature in limits:
            low, high = limits[feature]
            result[key] = (float(inverse(low)), float(inverse(high)))
    return result


def make_prediction(
    request: PredictionRequest, registry: ModelRegistry, database: Database
) -> PredictionResponse:
    predictor = registry.get(request.scenario.value)
    validation = review_inputs(request, predictor)
    values = request.model_dump(exclude={"scenario", "qib_excludes_anchor"}, mode="json")
    row = prepare_input(values, request.scenario.value, request.qib_excludes_anchor)
    result = predictor.predict_frame(row).iloc[0]
    metrics = registry.metrics(request.scenario.value)["test"]
    typical = metrics["regression"]["mae"]
    if request.scenario == SCENARIO_B:
        key = "regression_with_gmp" if request.gmp is not None else "regression_without_gmp"
        typical = metrics.get(key, metrics["regression"])["mae"]

    gain = round(float(result["predicted_gain_pct"]), 2)
    response = PredictionResponse(
        prediction_id=new_id(),
        company_name=request.company_name,
        scenario=request.scenario,
        predicted_gain_pct=gain,
        issue_price=request.issue_price,
        estimated_listing_price=round(request.issue_price * (1 + gain / 100), 2),
        category=result["category"],
        category_ranges=category_ranges(),
        interval=IntervalOut(
            level=predictor.interval_level,
            low_pct=round(float(result["low_pct"]), 2),
            high_pct=round(float(result["high_pct"]), 2),
            low_price=round(float(result["low_price"]), 2),
            high_price=round(float(result["high_price"]), 2),
            method="Split conformal interval calibrated on the validation year",
        ),
        starting_estimate_pct=round(float(result["starting_estimate_pct"]), 2),
        typical_error_pct=round(typical, 2),
        model_version=predictor.version,
        training_data=predictor.data_label,
        context_as_of=predictor.context["as_of"],
        validation=validation,
        disclaimer=DISCLAIMER,
    )
    _store(request, response, database)
    return response


def _store(request: PredictionRequest, response: PredictionResponse, database: Database) -> None:
    """Save the forecast. A database problem must not hide the result from the user."""
    try:
        with database.session() as session:
            session.add(
                Prediction(
                    id=response.prediction_id,
                    company_name=request.company_name,
                    scenario=request.scenario.value,
                    model_version=response.model_version,
                    inputs=request.model_dump(mode="json", exclude={"company_name", "scenario"}),
                    predicted_gain_pct=response.predicted_gain_pct,
                    estimated_listing_price=response.estimated_listing_price,
                    category=response.category,
                    low_pct=response.interval.low_pct,
                    high_pct=response.interval.high_pct,
                )
            )
    except SQLAlchemyError:
        logger.exception("could not store prediction %s", response.prediction_id)
