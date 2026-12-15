"""Load exported ml-pipeline artifacts once and run inference with explanations."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from src.ml_pipeline.explain import explain_prediction
from src.ml_pipeline.preprocess import clean_text

MODEL_FILENAME = "best_model.joblib"
VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
METADATA_FILENAME = "model_metadata.json"


class ArtifactsNotFoundError(FileNotFoundError):
    """Raised when required model artifacts are missing from the models directory."""


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    explanation: dict[str, Any]
    inference_ms: float

    @property
    def is_suspicious(self) -> bool:
        return self.label != "Legitimate"


class Predictor:
    """Wraps the fitted TF-IDF vectorizer and classifier exported by ml-pipeline."""

    def __init__(self, model: Any, vectorizer: Any, metadata: dict[str, Any] | None = None):
        self.model = model
        self.vectorizer = vectorizer
        self.metadata = metadata or {}
        self.classes: list[str] = [str(c) for c in model.classes_]

    @property
    def model_name(self) -> str | None:
        return self.metadata.get("model_name")

    @classmethod
    def from_dir(cls, models_dir: Path) -> Predictor:
        """Load artifacts from ``models_dir``; metadata is optional, model + vectorizer are not."""
        model_path = models_dir / MODEL_FILENAME
        vectorizer_path = models_dir / VECTORIZER_FILENAME
        missing = [p.name for p in (model_path, vectorizer_path) if not p.exists()]
        if missing:
            raise ArtifactsNotFoundError(
                f"Missing model artifacts in {models_dir}: {', '.join(missing)}"
            )

        metadata_path = models_dir / METADATA_FILENAME
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        )
        return cls(
            model=joblib.load(model_path),
            vectorizer=joblib.load(vectorizer_path),
            metadata=metadata,
        )

    def predict(self, text: str) -> Prediction:
        """Classify raw message text, returning label, probabilities, and an explanation."""
        start = time.perf_counter()
        features = self.vectorizer.transform([clean_text(text)])
        probs = self.model.predict_proba(features)[0]
        best_idx = int(probs.argmax())
        label = self.classes[best_idx]
        explanation = explain_prediction(text, self.vectorizer, self.model, label)
        elapsed_ms = (time.perf_counter() - start) * 1000

        return Prediction(
            label=label,
            confidence=round(float(probs[best_idx]), 4),
            probabilities={c: round(float(p), 4) for c, p in zip(self.classes, probs, strict=True)},
            explanation=explanation,
            inference_ms=round(elapsed_ms, 2),
        )
