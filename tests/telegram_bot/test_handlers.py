"""Unit tests for Telegram command and message handlers and config loading."""

from types import SimpleNamespace

import httpx
import pytest

from src.telegram_bot.api_client import PredictionAPIClient
from src.telegram_bot.config import ConfigurationError, load_settings
from src.telegram_bot.formatter import HELP_TEXT, WELCOME_TEXT
from src.telegram_bot.handlers import (
    UNSUPPORTED_TEXT,
    analyze_message,
    help_command,
    start_command,
    unsupported_message,
)

pytestmark = pytest.mark.anyio


class _FakeMessage:
    def __init__(self, text: str | None = None, caption: str | None = None):
        self.text = text
        self.caption = caption
        self.replies: list[str] = []

    async def reply_text(self, text: str) -> None:
        self.replies.append(text)


def _fake_update(text: str | None = None, caption: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(message=_FakeMessage(text=text, caption=caption))


def _fake_context(api_client: PredictionAPIClient | None = None) -> SimpleNamespace:
    return SimpleNamespace(bot_data={"api_client": api_client})


async def test_start_and_help_commands() -> None:
    u_start = _fake_update(text="/start")
    u_help = _fake_update(text="/help")

    await start_command(u_start, _fake_context())
    await help_command(u_help, _fake_context())

    assert u_start.message.replies == [WELCOME_TEXT]
    assert u_help.message.replies == [HELP_TEXT]


async def test_analyze_message_replies_with_formatted_prediction() -> None:
    payload = {
        "label": "Spam",
        "confidence": 0.91,
        "probabilities": {"Legitimate": 0.04, "Spam": 0.91, "Scam": 0.05},
        "is_suspicious": True,
        "explanation": {"keywords": ["sale"], "cues": [], "summary": "key terms: sale"},
        "model_name": "svm",
        "inference_ms": 1.2,
    }
    client = PredictionAPIClient(
        "http://127.0.0.1:8000",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload)),
    )
    update = _fake_update(caption="50% OFF flash sale today!")

    await analyze_message(update, _fake_context(client))

    assert len(update.message.replies) == 1
    assert "⚠️ Spam (91.0% confidence)" in update.message.replies[0]
    assert "Why: key terms: sale" in update.message.replies[0]


async def test_analyze_message_handles_api_failure_gracefully() -> None:
    client = PredictionAPIClient(
        "http://127.0.0.1:8000",
        transport=httpx.MockTransport(lambda req: httpx.Response(503, json={"detail": "down"})),
    )
    update = _fake_update(text="Check this message")

    await analyze_message(update, _fake_context(client))

    assert len(update.message.replies) == 1
    assert "not loaded" in update.message.replies[0].lower()


async def test_unsupported_message_replies_with_guidance() -> None:
    update = _fake_update()
    await unsupported_message(update, _fake_context())
    assert update.message.replies == [UNSUPPORTED_TEXT]


def test_load_settings_requires_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    with pytest.raises(ConfigurationError, match="TELEGRAM_BOT_TOKEN"):
        load_settings()

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:ABC-DEF")
    monkeypatch.setenv("PREDICTION_API_URL", "http://localhost:8000/")
    settings = load_settings()
    assert settings.bot_token == "123456:ABC-DEF"
    assert settings.api_url == "http://localhost:8000"
