"""Unit tests for keyword selection in explanations."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from src.ml_pipeline.explain import extract_top_keywords


class _LinearStub:
    """Minimal linear model exposing classes_ and coef_."""

    def __init__(self, classes: list[str], coef: np.ndarray):
        self.classes_ = np.array(classes)
        self.coef_ = coef


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2)).fit(
        ["verify your bank pin at url", "see you at the library", "win free prize now"]
    )


def test_keywords_skip_stop_words_and_stop_word_only_bigrams() -> None:
    vec = _vectorizer()
    n = len(vec.get_feature_names_out())
    model = _LinearStub(["Legitimate", "Scam"], np.vstack([-np.ones(n), np.ones(n)]))

    keywords = extract_top_keywords("verify your bank pin at url", vec, model, "Scam", top_k=20)

    assert {"verify", "bank", "pin", "url", "bank pin"} <= set(keywords)
    for filler in ("your", "at", "your bank", "at url", "verify your"):
        assert filler not in keywords


def test_keywords_skip_terms_pushing_away_from_label() -> None:
    vec = _vectorizer()
    names = list(vec.get_feature_names_out())
    weights = np.ones(len(names))
    weights[names.index("library")] = -2.0
    model = _LinearStub(["Legitimate", "Scam"], np.vstack([-weights, weights]))

    keywords = extract_top_keywords("verify library", vec, model, "Scam")

    assert keywords == ["verify"]


def test_naive_bayes_keywords_use_relative_weights() -> None:
    texts = ["verify bank pin", "verify account pin", "library lecture today", "lecture room today"]
    labels = ["Scam", "Scam", "Legitimate", "Legitimate"]
    vec = TfidfVectorizer().fit(texts)
    model = MultinomialNB().fit(vec.transform(texts), labels)

    keywords = extract_top_keywords("verify pin lecture", vec, model, "Scam")

    assert keywords[:2] == ["pin", "verify"] or keywords[:2] == ["verify", "pin"]
    assert "lecture" not in keywords
