"""POST /api/predict and the admin view of stored predictions."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select

from backend.schemas.ipo_schema import PredictionRequest, PredictionResponse
from backend.security import rate_limit, require_admin
from backend.services.prediction_service import make_prediction
from database.models import Prediction

router = APIRouter(prefix="/api", tags=["Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(rate_limit("predict_limit_per_minute", "predict"))],
)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    """Forecast the listing gain of one IPO. The model is never retrained here."""
    return make_prediction(payload, request.app.state.registry, request.app.state.database)


@router.get("/predictions", dependencies=[Depends(require_admin)])
def prediction_history(request: Request, limit: int = Query(50, ge=1, le=500)) -> list[dict]:
    """Stored forecasts, newest first. Needs the admin key."""
    with request.app.state.database.session() as session:
        rows = session.scalars(
            select(Prediction).order_by(Prediction.created_at.desc()).limit(limit)
        ).all()
        return [
            {column.key: getattr(row, column.key) for column in Prediction.__table__.columns}
            for row in rows
        ]
