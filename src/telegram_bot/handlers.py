"""Telegram command and message handlers."""

from __future__ import annotations

import logging
from typing import Any

from telegram import Update
from telegram.ext import ContextTypes

from src.telegram_bot.api_client import PredictionAPIClient, PredictionAPIError
from src.telegram_bot.formatter import HELP_TEXT, WELCOME_TEXT, format_prediction

logger = logging.getLogger("telegram_bot")

UNSUPPORTED_TEXT = (
    "I can only analyze text messages (or captions on forwarded media). "
    "Please forward or paste the text you want me to check."
)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reply to /start with a short introduction."""
    if update.message is not None:
        await update.message.reply_text(WELCOME_TEXT)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reply to /help with usage instructions and category descriptions."""
    if update.message is not None:
        await update.message.reply_text(HELP_TEXT)


async def analyze_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Classify an incoming or forwarded text/caption message via prediction-api."""
    message = update.message
    if message is None:
        return

    raw_text = (message.text or message.caption or "").strip()
    if not raw_text:
        await message.reply_text(UNSUPPORTED_TEXT)
        return

    api_client: PredictionAPIClient = context.bot_data["api_client"]
    try:
        result = await api_client.predict(raw_text)
    except PredictionAPIError as exc:
        logger.warning("Prediction API error (status=%s): %s", exc.status_code, exc.user_message)
        await message.reply_text(exc.user_message)
        return

    logger.info(
        "Classified message: label=%s confidence=%.4f inference_ms=%.2f",
        result.label,
        result.confidence,
        result.inference_ms,
    )
    await message.reply_text(format_prediction(result))


async def unsupported_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reply to non-text messages (e.g., stickers, voice) that have no caption."""
    if update.message is not None:
        await update.message.reply_text(UNSUPPORTED_TEXT)


def register_handlers(application: Any) -> None:
    """Attach command and message handlers to a python-telegram-bot Application."""
    from telegram.ext import CommandHandler, MessageHandler, filters

    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(
        MessageHandler((filters.TEXT | filters.CAPTION) & ~filters.COMMAND, analyze_message)
    )
    application.add_handler(
        MessageHandler(~filters.TEXT & ~filters.CAPTION & ~filters.COMMAND, unsupported_message)
    )
