"""HTTP contract tests for /health and /predict."""

import pytest
from fastapi.testclient import TestClient


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] in {
        "naive_bayes",
        "logistic_regression",
        "svm",
        "random_forest",
        "soft_voting_ensemble",
    }
    assert set(body["classes"]) == {"Legitimate", "Spam", "Scam"}


def test_predict_returns_full_contract(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={"text": "URGENT: your account is locked. Verify your PIN at http://bad.example.com"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"Legitimate", "Spam", "Scam"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"]) == {"Legitimate", "Spam", "Scam"}
    assert body["probabilities"][body["label"]] == body["confidence"]
    assert body["is_suspicious"] == (body["label"] != "Legitimate")
    assert set(body["explanation"]) == {"keywords", "cues", "summary"}
    assert "Contains a link/URL" in body["explanation"]["cues"]
    assert body["model_name"] in {
        "naive_bayes",
        "logistic_regression",
        "svm",
        "random_forest",
        "soft_voting_ensemble",
    }
    assert body["inference_ms"] >= 0


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "   \n\t "},
        {"text": "a" * 201},  # client fixture uses max_text_length=200
        {},
        {"text": 123},
        {"message": "wrong field"},
    ],
    ids=["empty", "whitespace", "too-long", "missing", "non-string", "wrong-field"],
)
def test_predict_rejects_invalid_input(client: TestClient, payload: dict) -> None:
    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_accepts_text_at_max_length(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "a" * 200})

    assert response.status_code == 200


def test_degraded_app_reports_missing_model(degraded_client: TestClient) -> None:
    health = degraded_client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "degraded",
        "model_loaded": False,
        "model_name": None,
        "classes": [],
    }

    predict = degraded_client.post("/predict", json={"text": "hello there"})
    assert predict.status_code == 503
    assert "Model not loaded" in predict.json()["detail"]
