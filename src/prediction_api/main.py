"""FastAPI application exposing /health and /predict for the Telegram bot."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError

from src.prediction_api.config import Settings, load_settings
from src.prediction_api.predictor import ArtifactsNotFoundError, Predictor
from src.prediction_api.schemas import (
    Explanation,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger("prediction_api")


def create_app(models_dir: Path | None = None, max_text_length: int | None = None) -> FastAPI:
    """Build the API; arguments override environment settings (used by tests)."""
    env = load_settings()
    settings = Settings(
        models_dir=models_dir if models_dir is not None else env.models_dir,
        max_text_length=max_text_length if max_text_length is not None else env.max_text_length,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.predictor = Predictor.from_dir(settings.models_dir)
            logger.info("Loaded model '%s'", app.state.predictor.model_name)
        except ArtifactsNotFoundError as exc:
            app.state.predictor = None
            logger.warning("%s. /predict will return 503 until the model is trained.", exc)
        yield

    app = FastAPI(
        title="Telegram Spam & Scam Detection API",
        version="0.1.0",
        description="Classifies messages as Legitimate, Spam, or Scam with an explanation.",
        lifespan=lifespan,
    )

    def get_predictor(request: Request) -> Predictor:
        predictor: Predictor | None = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Model not loaded. Run the training pipeline "
                    "(uv run python -m src.ml_pipeline.train) and restart the API."
                ),
            )
        return predictor

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        predictor: Predictor | None = getattr(request.app.state, "predictor", None)
        if predictor is None:
            return HealthResponse(
                status="degraded", model_loaded=False, model_name=None, classes=[]
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=predictor.model_name,
            classes=predictor.classes,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        text = body.text
        if not text.strip():
            raise RequestValidationError(
                [{"loc": ("body", "text"), "msg": "text must not be empty", "type": "value_error"}]
            )
        if len(text) > settings.max_text_length:
            raise RequestValidationError(
                [
                    {
                        "loc": ("body", "text"),
                        "msg": f"text must be at most {settings.max_text_length} characters",
                        "type": "value_error",
                    }
                ]
            )

        predictor = get_predictor(request)
        result = predictor.predict(text)
        return PredictResponse(
            label=result.label,
            confidence=result.confidence,
            probabilities=result.probabilities,
            is_suspicious=result.is_suspicious,
            explanation=Explanation(**result.explanation),
            model_name=predictor.model_name,
            inference_ms=result.inference_ms,
        )

    return app


app = create_app()
