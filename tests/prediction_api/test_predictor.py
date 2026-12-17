"""Unit tests for artifact loading and inference in Predictor."""

from pathlib import Path

import pytest

from src.prediction_api.predictor import ArtifactsNotFoundError, Predictor


def test_from_dir_loads_artifacts_and_metadata(models_dir: Path) -> None:
    predictor = Predictor.from_dir(models_dir)

    assert set(predictor.classes) == {"Legitimate", "Spam", "Scam"}
    assert predictor.model_name in {
        "naive_bayes",
        "logistic_regression",
        "svm",
        "random_forest",
        "soft_voting_ensemble",
    }


def test_predict_returns_consistent_probabilities_and_explanation(models_dir: Path) -> None:
    predictor = Predictor.from_dir(models_dir)

    result = predictor.predict("URGENT! Verify your bank OTP at http://phish.example.com now!")

    assert result.label in predictor.classes
    assert set(result.probabilities) == set(predictor.classes)
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-3
    assert result.confidence == max(result.probabilities.values())
    assert result.probabilities[result.label] == result.confidence
    assert result.is_suspicious == (result.label != "Legitimate")
    assert "Contains a link/URL" in result.explanation["cues"]
    assert isinstance(result.explanation["keywords"], list)
    assert result.explanation["summary"]
    assert result.inference_ms >= 0


def test_predict_handles_text_with_no_known_vocabulary(models_dir: Path) -> None:
    predictor = Predictor.from_dir(models_dir)

    result = predictor.predict("🙂🙂🙂")

    assert result.label in predictor.classes
    assert result.explanation["keywords"] == []


def test_from_dir_raises_when_artifacts_missing(tmp_path: Path) -> None:
    with pytest.raises(ArtifactsNotFoundError, match="best_model.joblib"):
        Predictor.from_dir(tmp_path)
