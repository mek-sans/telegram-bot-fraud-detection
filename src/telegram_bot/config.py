"""Environment-driven settings for the Telegram bot."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_API_TIMEOUT = 10.0


class ConfigurationError(ValueError):
    """Raised when required bot configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    bot_token: str
    api_url: str
    api_timeout: float


def load_settings() -> Settings:
    """Load bot settings from .env / environment variables."""
    load_dotenv()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or token == "your_bot_token_here":
        raise ConfigurationError(
            "TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and add your BotFather token."
        )

    api_url = os.environ.get("PREDICTION_API_URL", DEFAULT_API_URL).strip().rstrip("/")
    raw_timeout = os.environ.get("PREDICTION_API_TIMEOUT", str(DEFAULT_API_TIMEOUT)).strip()
    try:
        api_timeout = float(raw_timeout)
    except ValueError as exc:
        raise ConfigurationError(f"Invalid PREDICTION_API_TIMEOUT: {raw_timeout!r}") from exc
    if api_timeout <= 0:
        raise ConfigurationError("PREDICTION_API_TIMEOUT must be greater than 0.")

    return Settings(bot_token=token, api_url=api_url, api_timeout=api_timeout)
