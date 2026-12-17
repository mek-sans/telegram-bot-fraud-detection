"""Unit tests for Telegram reply formatting."""

from src.telegram_bot.api_client import PredictionResult
from src.telegram_bot.formatter import format_prediction


def _make_result(label: str, confidence: float, summary: str) -> PredictionResult:
    return PredictionResult(
        label=label,
        confidence=confidence,
        probabilities={"Legitimate": 0.1, "Spam": 0.1, "Scam": 0.8},
        is_suspicious=label != "Legitimate",
        explanation={"keywords": [], "cues": [], "summary": summary},
        model_name="svm",
        inference_ms=1.5,
    )


def test_format_scam_includes_badge_confidence_and_summary() -> None:
    text = format_prediction(_make_result("Scam", 0.9731, "Contains a link/URL"))
    assert "🚨 Scam (97.3% confidence)" in text
    assert "Why: Contains a link/URL" in text


def test_format_spam_and_legitimate_badges() -> None:
    spam_text = format_prediction(_make_result("Spam", 0.85, "key terms: sale, free"))
    legit_text = format_prediction(_make_result("Legitimate", 0.99, ""))

    assert spam_text.startswith("⚠️ Spam (85.0% confidence)")
    assert legit_text == "✅ Legitimate (99.0% confidence)"


def test_format_low_confidence_adds_borderline_warning() -> None:
    text = format_prediction(_make_result("Scam", 0.52, "key terms: url"))
    assert "🚨 Scam (52.0% confidence)" in text
    assert "Low confidence" in text
    assert "Why: key terms: url" in text
