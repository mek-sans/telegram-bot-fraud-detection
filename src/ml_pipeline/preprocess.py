"""Text cleaning and label normalization utilities."""

import re

LABEL_MAP: dict[str, str] = {
    "ham": "Legitimate",
    "legitimate": "Legitimate",
    "legit": "Legitimate",
    "normal": "Legitimate",
    "0": "Legitimate",
    "spam": "Spam",
    "1": "Spam",
    "smishing": "Scam",
    "scam": "Scam",
    "phishing": "Scam",
    "2": "Scam",
}

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PHONE_PATTERN = re.compile(r"(?:\+?\d[\d\-\s().]{6,}\d)")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_label(raw_label: object) -> str | None:
    """Map raw dataset labels to canonical classes (Legitimate, Spam, Scam)."""
    if raw_label is None:
        return None
    key = str(raw_label).strip().lower()
    return LABEL_MAP.get(key)


def clean_text(text: object) -> str:
    """Normalize message text while preserving URL and phone cues as tokens."""
    if text is None:
        return ""
    value = str(text).strip().lower()
    if not value or value == "nan":
        return ""
    value = _URL_PATTERN.sub(" <url> ", value)
    value = _PHONE_PATTERN.sub(" <phone> ", value)
    value = _WHITESPACE_PATTERN.sub(" ", value)
    return value.strip()
