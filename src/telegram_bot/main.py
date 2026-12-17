"""Entrypoint for running the Telegram bot with long polling."""

from __future__ import annotations

import logging
import sys

from telegram.ext import Application

from src.telegram_bot.api_client import PredictionAPIClient
from src.telegram_bot.config import ConfigurationError, Settings, load_settings
from src.telegram_bot.handlers import register_handlers


def build_application(settings: Settings) -> Application:
    """Construct the python-telegram-bot Application and wire the API client."""
    application = Application.builder().token(settings.bot_token).build()
    application.bot_data["api_client"] = PredictionAPIClient(
        base_url=settings.api_url,
        timeout=settings.api_timeout,
    )
    register_handlers(application)
    return application


def main() -> None:
    """Load settings, build the bot application, and start long polling."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    app = build_application(settings)
    logging.getLogger("telegram_bot").info(
        "Starting Telegram bot (polling). Prediction API: %s", settings.api_url
    )
    app.run_polling()


if __name__ == "__main__":
    main()
