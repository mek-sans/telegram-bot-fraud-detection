"""Explanation utilities combining model feature weights and heuristic cues."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.ml_pipeline.preprocess import clean_text

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s().]{6,}\d)")
_URGENCY_RE = re.compile(
    r"\b(?:urgent|immediately|act now|expires?|suspended|locked|verify|confirm)\b",
    re.IGNORECASE,
)
_FINANCIAL_RE = re.compile(
    r"(?:\$|£|€|\b(?:bank|otp|pin|password|prize|winner|won|claim|reward|cash|loan|credit)\b)",
    re.IGNORECASE,
)


def extract_heuristic_cues(raw_text: str) -> list[str]:
    """Identify human-readable suspicious patterns in raw message text."""
    cues: list[str] = []
    if _URL_RE.search(raw_text):
        cues.append("Contains a link/URL")
    if _URGENCY_RE.search(raw_text):
        cues.append("Uses urgency or account-verification language")
    if _FINANCIAL_RE.search(raw_text):
        cues.append("Mentions money, prizes, or sensitive credentials")
    if _PHONE_RE.search(raw_text):
        cues.append("Includes a phone number or callback prompt")
    return cues


def _is_informative_term(term: str) -> bool:
    """Reject terms made of stop words, e.g. 'is', 'your', 'for the', 'at url'."""
    return all(token not in ENGLISH_STOP_WORDS for token in term.split())


def _get_class_weights(model: Any, class_idx: int) -> np.ndarray | None:
    """Extract per-feature weights for a target class; positive means 'pushes toward class'."""
    if hasattr(model, "coef_"):
        coef = model.coef_
        return coef[class_idx] if coef.ndim > 1 else coef
    if hasattr(model, "feature_log_prob_"):
        # Raw log-probs are all negative; compare against the other classes instead.
        log_prob = model.feature_log_prob_
        others = np.delete(log_prob, class_idx, axis=0)
        return log_prob[class_idx] - others.mean(axis=0)
    if hasattr(model, "calibrated_classifiers_"):
        coefs = [
            clf.estimator.coef_[class_idx]
            for clf in model.calibrated_classifiers_
            if hasattr(clf.estimator, "coef_")
        ]
        if coefs:
            return np.mean(coefs, axis=0)
    if hasattr(model, "estimators_"):
        sub_weights = [
            w for est in model.estimators_ if (w := _get_class_weights(est, class_idx)) is not None
        ]
        if sub_weights:
            return np.mean(sub_weights, axis=0)
    return None


def extract_top_keywords(
    cleaned_text: str,
    vectorizer: Any,
    model: Any,
    predicted_label: str,
    top_k: int = 5,
) -> list[str]:
    """Return top TF-IDF terms in the message that push toward ``predicted_label``.

    Stop-word-only terms and terms that push away from the label are skipped.
    """
    vec = vectorizer.transform([cleaned_text])
    nonzero_indices = vec.nonzero()[1]
    if len(nonzero_indices) == 0:
        return []

    feature_names = vectorizer.get_feature_names_out()
    classes = list(getattr(model, "classes_", []))
    weights = None
    if predicted_label in classes:
        weights = _get_class_weights(model, classes.index(predicted_label))

    scored: list[tuple[float, str]] = []
    for idx in nonzero_indices:
        term = str(feature_names[idx])
        if not _is_informative_term(term):
            continue
        tfidf_val = float(vec[0, idx])
        score = tfidf_val * float(weights[idx]) if weights is not None else tfidf_val
        if score <= 0:
            continue
        scored.append((score, term))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [term for _, term in scored[:top_k]]


def explain_prediction(
    raw_text: str,
    vectorizer: Any,
    model: Any,
    predicted_label: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """Build a structured explanation combining top keywords and heuristic cues."""
    cleaned = clean_text(raw_text)
    keywords = extract_top_keywords(cleaned, vectorizer, model, predicted_label, top_k=top_k)
    cues = extract_heuristic_cues(raw_text)

    if predicted_label == "Legitimate":
        summary = "No strong spam or scam indicators detected."
    else:
        parts: list[str] = []
        if cues:
            parts.append("; ".join(cues))
        if keywords:
            parts.append(f"key terms: {', '.join(keywords)}")
        summary = (
            " | ".join(parts) if parts else f"Classified as {predicted_label} by text pattern."
        )

    return {
        "keywords": keywords,
        "cues": cues,
        "summary": summary,
    }
