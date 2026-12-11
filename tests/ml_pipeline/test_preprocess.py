"""Unit tests for text cleaning and label normalization."""

from src.ml_pipeline.preprocess import clean_text, normalize_label


def test_normalize_label_maps_known_variants() -> None:
    assert normalize_label("ham") == "Legitimate"
    assert normalize_label("Legitimate") == "Legitimate"
    assert normalize_label("SPAM") == "Spam"
    assert normalize_label("smishing") == "Scam"
    assert normalize_label("Phishing") == "Scam"
    assert normalize_label("unknown") is None
    assert normalize_label(None) is None


def test_clean_text_normalizes_urls_phones_and_whitespace() -> None:
    raw = "  URGENT! Visit https://evil.example.com/login or call +855 12 345 678  now! "
    cleaned = clean_text(raw)
    assert "<url>" in cleaned
    assert "<phone>" in cleaned
    assert "https://" not in cleaned
    assert "  " not in cleaned


def test_clean_text_handles_empty_and_none() -> None:
    assert clean_text(None) == ""
    assert clean_text("   ") == ""
    assert clean_text("nan") == ""
