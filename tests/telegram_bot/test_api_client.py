"""Unit tests for PredictionAPIClient using httpx.MockTransport."""

import httpx
import pytest

from src.telegram_bot.api_client import PredictionAPIClient, PredictionAPIError

pytestmark = pytest.mark.anyio


async def test_predict_parses_200_response() -> None:
    payload = {
        "label": "Scam",
        "confidence": 0.9731,
        "probabilities": {"Legitimate": 0.0042, "Scam": 0.9731, "Spam": 0.0227},
        "is_suspicious": True,
        "explanation": {
            "keywords": ["verify", "pin"],
            "cues": ["Contains a link/URL"],
            "summary": "Contains a link/URL | key terms: verify, pin",
        },
        "model_name": "svm",
        "inference_ms": 2.1,
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    client = PredictionAPIClient("http://127.0.0.1:8000", transport=transport)

    result = await client.predict("Verify your PIN at http://evil.com")

    assert result.label == "Scam"
    assert result.confidence == 0.9731
    assert result.is_suspicious is True
    assert result.explanation["keywords"] == ["verify", "pin"]


async def test_predict_handles_503_model_not_loaded() -> None:
    transport = httpx.MockTransport(
        lambda req: httpx.Response(503, json={"detail": "Model not loaded."})
    )
    client = PredictionAPIClient("http://127.0.0.1:8000", transport=transport)

    with pytest.raises(PredictionAPIError) as exc_info:
        await client.predict("hello")

    assert exc_info.value.status_code == 503
    assert "not loaded" in exc_info.value.user_message.lower()


async def test_predict_handles_422_validation_error() -> None:
    transport = httpx.MockTransport(
        lambda req: httpx.Response(422, json={"detail": "Too long"})
    )
    client = PredictionAPIClient("http://127.0.0.1:8000", transport=transport)

    with pytest.raises(PredictionAPIError) as exc_info:
        await client.predict("x" * 5000)

    assert exc_info.value.status_code == 422
    assert "4,096" in exc_info.value.user_message


async def test_predict_handles_connection_error() -> None:
    def fail(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    client = PredictionAPIClient("http://127.0.0.1:8000", transport=httpx.MockTransport(fail))

    with pytest.raises(PredictionAPIError) as exc_info:
        await client.predict("hello")

    assert exc_info.value.status_code is None
    assert "unreachable" in exc_info.value.user_message.lower()
