"""Async HTTP client for calling prediction-api."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class PredictionAPIError(RuntimeError):
    """Error raised when prediction-api cannot classify a message."""

    def __init__(self, user_message: str, status_code: int | None = None):
        super().__init__(user_message)
        self.user_message = user_message
        self.status_code = status_code


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    probabilities: dict[str, float]
    is_suspicious: bool
    explanation: dict[str, Any]
    model_name: str | None
    inference_ms: float


class PredictionAPIClient:
    """Calls GET /health and POST /predict on the prediction API."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self._transport,
        )

    async def predict(self, text: str) -> PredictionResult:
        """Send message text to POST /predict and return the parsed result."""
        try:
            async with self._client() as client:
                response = await client.post("/predict", json={"text": text})
        except httpx.TimeoutException as exc:
            raise PredictionAPIError(
                "The prediction service timed out. Please try again in a moment."
            ) from exc
        except httpx.HTTPError as exc:
            raise PredictionAPIError(
                "The prediction service is currently unreachable. "
                "Please make sure the API is running."
            ) from exc

        if response.status_code == 503:
            raise PredictionAPIError(
                "The ML model is not loaded yet. "
                "Please ask the admin to train and restart the API.",
                status_code=503,
            )
        if response.status_code == 422:
            raise PredictionAPIError(
                "That message could not be analyzed (it may be empty or exceed 4,096 characters).",
                status_code=422,
            )
        if response.status_code >= 400:
            raise PredictionAPIError(
                f"Prediction service returned an unexpected error (HTTP {response.status_code}).",
                status_code=response.status_code,
            )

        data = response.json()
        return PredictionResult(
            label=str(data["label"]),
            confidence=float(data["confidence"]),
            probabilities={str(k): float(v) for k, v in data["probabilities"].items()},
            is_suspicious=bool(data["is_suspicious"]),
            explanation=dict(data["explanation"]),
            model_name=data.get("model_name"),
            inference_ms=float(data["inference_ms"]),
        )
