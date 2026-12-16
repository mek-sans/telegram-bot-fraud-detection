"""Pydantic request/response models defining the prediction API contract."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        description="Raw message text to classify (e.g. a forwarded Telegram message).",
        examples=["URGENT: your bank account is locked. Verify your PIN at http://bit.ly/x"],
    )


class Explanation(BaseModel):
    keywords: list[str] = Field(description="Top TF-IDF terms pushing toward the predicted label.")
    cues: list[str] = Field(description="Human-readable suspicious patterns found in the text.")
    summary: str = Field(description="One-line explanation suitable for showing to users.")


class PredictResponse(BaseModel):
    label: str = Field(description="Predicted class: Legitimate, Spam, or Scam.")
    confidence: float = Field(ge=0.0, le=1.0, description="Probability of the predicted label.")
    probabilities: dict[str, float] = Field(description="Probability for every class.")
    is_suspicious: bool = Field(description="True when the label is not Legitimate.")
    explanation: Explanation
    model_name: str | None = Field(description="Name of the trained model serving the request.")
    inference_ms: float = Field(description="Server-side inference time in milliseconds.")


class HealthResponse(BaseModel):
    status: str = Field(description='"ok" when a model is loaded, otherwise "degraded".')
    model_loaded: bool
    model_name: str | None
    classes: list[str]
