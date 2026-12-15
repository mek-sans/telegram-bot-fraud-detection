"""Environment-driven settings for the prediction API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.ml_pipeline.config import MODELS_DIR

DEFAULT_MAX_TEXT_LENGTH = 4096  # Telegram's own maximum message length.


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    max_text_length: int


def load_settings() -> Settings:
    """Read settings from environment variables, falling back to project defaults."""
    models_dir = Path(os.environ.get("PREDICTION_API_MODELS_DIR", str(MODELS_DIR)))
    max_text_length = int(
        os.environ.get("PREDICTION_API_MAX_TEXT_LENGTH", str(DEFAULT_MAX_TEXT_LENGTH))
    )
    return Settings(models_dir=models_dir, max_text_length=max_text_length)
