"""User-facing message formatting for the Telegram bot."""

from __future__ import annotations

from src.telegram_bot.api_client import PredictionResult

CONFIDENCE_THRESHOLD = 0.60

_LABEL_BADGES: dict[str, str] = {
    "Legitimate": "✅ Legitimate",
    "Spam": "⚠️ Spam",
    "Scam": "🚨 Scam",
}

WELCOME_TEXT = (
    "👋 Hi! I'm the Spam & Scam Detection Bot.\n\n"
    "Forward or paste any suspicious message here and I'll classify it as "
    "Legitimate, Spam, or Scam — and explain why.\n\n"
    "Send /help to see how each category works."
)

HELP_TEXT = (
    "ℹ️ How to use this bot:\n"
    "• Forward any suspicious message to this chat, or paste its text directly.\n\n"
    "Categories:\n"
    "✅ Legitimate — Normal conversation or safe notification.\n"
    "⚠️ Spam — Unwanted promotions, ads, or bulk marketing.\n"
    "🚨 Scam — Phishing links, fake bank/OTP alerts, or fraudulent offers.\n\n"
    "Note: Only text messages (and media captions) are supported."
)


def format_prediction(result: PredictionResult) -> str:
    """Format a PredictionResult into a concise Telegram reply."""
    badge = _LABEL_BADGES.get(result.label, result.label)
    header = f"{badge} ({result.confidence:.1%} confidence)"
    lines = [header]
    if result.confidence < CONFIDENCE_THRESHOLD:
        lines.append("⚠️ Low confidence — this message is borderline; please verify manually.")
    summary = str(result.explanation.get("summary", "")).strip()
    if summary:
        lines.append(f"\nWhy: {summary}")
    return "\n".join(lines)
