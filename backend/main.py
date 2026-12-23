"""FastAPI application. Run with: uvicorn backend.main:app --reload"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from backend.config import Settings, get_settings
from backend.routes import analytics, dataset, model, prediction
from backend.schemas.ipo_schema import HealthOut
from backend.security import SlidingWindowLimiter, log_requests
from backend.services.model_service import RetrainService, register_active_version
from database.connection import Database
from database.seed import seed_if_needed
from src.config import ARTIFACT_DIR
from src.inference.predict import ArtifactError, ModelRegistry

logger = logging.getLogger("ipo.api")

DESCRIPTION = """
Forecasts the listing gain of Indian IPOs with a PyTorch multi-task network.

* **pre_subscription** uses only facts known before bidding opens.
* **post_subscription** also uses subscription multiples and the grey market premium.

Educational project. Not investment advice.
"""


def create_app(settings: Settings | None = None, seed_path: Path | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    logging.getLogger("uvicorn.access").disabled = True  # replaced by our own request log

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(1)  # small instances share one CPU
        database = Database(settings.database_url)
        database.create_tables()
        seed_if_needed(database, seed_path)
        artifact_dir = Path(settings.artifact_dir) if settings.artifact_dir else ARTIFACT_DIR
        registry = ModelRegistry(artifact_dir)
        try:
            registry.load()
            register_active_version(database, registry)
            logger.info("model %s loaded", registry.version)
        except (ArtifactError, FileNotFoundError, KeyError, ValueError) as error:
            logger.error("model not loaded: %s", error)
        app.state.database = database
        app.state.registry = registry
        app.state.retrainer = RetrainService(database, registry)
        yield
        database.dispose()

    app = FastAPI(
        title="IPO Listing Gains API", version="1.0.0", description=DESCRIPTION, lifespan=lifespan
    )
    app.state.settings = settings
    app.state.limiter = SlidingWindowLimiter()
    app.add_middleware(GZipMiddleware, minimum_size=1_000)
    app.middleware("http")(log_requests)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        """Short, readable messages. The rejected value itself is not repeated."""
        problems = [
            {
                "field": ".".join(str(part) for part in item["loc"][1:]) or "request",
                "message": item["msg"].removeprefix("Value error, "),
            }
            for item in error.errors()
        ]
        return JSONResponse({"detail": problems}, status_code=422)

    @app.exception_handler(ArtifactError)
    async def model_unavailable(_request: Request, error: ArtifactError) -> JSONResponse:
        logger.error("model unavailable: %s", error)
        return JSONResponse({"detail": "The model is not available right now."}, status_code=503)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, error: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        logger.error("unexpected error %s: %s", request_id, type(error).__name__, exc_info=error)
        return JSONResponse(
            {"detail": "Something went wrong on the server.", "request_id": request_id},
            status_code=500,
        )

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health", response_model=HealthOut, tags=["Health"])
    def health(request: Request):
        database_ok = request.app.state.database.is_healthy()
        registry = request.app.state.registry
        ready = database_ok and registry.is_loaded
        body = HealthOut(
            status="ok" if ready else "degraded", database=database_ok,
            model_loaded=registry.is_loaded, model_version=registry.version,
        )
        return JSONResponse(body.model_dump(), status_code=200 if ready else 503)

    for module in (prediction, analytics, dataset, model):
        app.include_router(module.router)
    return app


app = create_app()
