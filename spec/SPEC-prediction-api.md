# Spec: Prediction API (`prediction-api`) — V1

## Objective
Expose the trained `ml-pipeline` classifier as a small HTTP service so the `telegram-bot` (and the
presentation / QA work) can classify a message as `Legitimate`, `Spam`, or `Scam` and receive a
confidence score plus a human-readable explanation — without importing any training or notebook code.

### User Stories / Acceptance Criteria
- As the `telegram-bot`, I can `POST /predict` with a message text and receive the predicted label,
  a confidence score, per-class probabilities, and an explanation (top keywords, heuristic cues, summary).
- As the `telegram-bot`, I can `GET /health` to check whether the service is up and whether a model is loaded.
- As a developer, I can start the service with one command; if the model artifacts are missing, the
  service still starts, `/health` reports `model_loaded: false`, and `/predict` returns `503` with a
  clear message instead of crashing.
- As a QA/presenter, I can read `inference_ms` from each prediction to report model latency
  (Proposal Step 5: response time).

## Tech Stack
- **Framework:** `fastapi>=0.115` (Pydantic v2 request/response validation, auto OpenAPI docs at `/docs`)
- **Server:** `uvicorn[standard]>=0.30`
- **Inference:** reuses `src.ml_pipeline.preprocess.clean_text` and `src.ml_pipeline.explain.explain_prediction`
  so serving-time text processing is identical to training-time processing.
- **Testing:** `pytest`, FastAPI `TestClient` (`httpx2`)

## Commands
```bash
# Prerequisite: model artifacts exist in models/ (see SPEC-ml-pipeline.md)
uv run python -m src.ml_pipeline.train

# Run the API (dev, auto-reload)
uv run uvicorn src.prediction_api.main:app --reload --port 8000

# Interactive docs
#   http://127.0.0.1:8000/docs

# Tests and lint
uv run pytest tests/prediction_api -v
uv run ruff check src/prediction_api tests/prediction_api
```

## Configuration (environment variables)
| Variable | Default | Purpose |
|---|---|---|
| `PREDICTION_API_MODELS_DIR` | `<project>/models` | Directory containing `best_model.joblib`, `tfidf_vectorizer.joblib`, `model_metadata.json` |
| `PREDICTION_API_MAX_TEXT_LENGTH` | `4096` | Max accepted message length (Telegram's own message limit is 4096 chars) |

## API Contract

### `GET /health` → `200`
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "svm",
  "classes": ["Legitimate", "Scam", "Spam"]
}
```
When artifacts are missing: `status: "degraded"`, `model_loaded: false`, `model_name: null`, `classes: []`
(still HTTP `200` so the process is reported alive; callers must check `model_loaded`).

### `POST /predict`
Request:
```json
{ "text": "URGENT: your bank account is locked. Verify your PIN at http://bit.ly/x" }
```
Response `200`:
```json
{
  "label": "Scam",
  "confidence": 0.9731,
  "probabilities": { "Legitimate": 0.0042, "Scam": 0.9731, "Spam": 0.0227 },
  "is_suspicious": true,
  "explanation": {
    "keywords": ["verify", "url", "locked", "pin", "bank"],
    "cues": [
      "Contains a link/URL",
      "Uses urgency or account-verification language",
      "Mentions money, prizes, or sensitive credentials"
    ],
    "summary": "Contains a link/URL; Uses urgency ... | key terms: verify, url, ..."
  },
  "model_name": "svm",
  "inference_ms": 1.87
}
```
- `confidence` = probability of the predicted `label` (rounded to 4 d.p.); `probabilities` sum to 1.
- `is_suspicious` = `label != "Legitimate"` (convenience flag for the bot).

Errors:
| Status | When |
|---|---|
| `422` | Missing `text`, non-string `text`, empty / whitespace-only `text`, or `text` longer than the max length |
| `503` | Model artifacts not loaded (`{"detail": "Model not loaded. Run the training pipeline ..."}`) |

## Project Structure
```text
src/prediction_api/
├── __init__.py
├── config.py        # Env-driven settings (models dir, max text length)
├── schemas.py       # Pydantic request/response models (the API contract above)
├── predictor.py     # Loads artifacts once; predict(text) -> label, probabilities, explanation
└── main.py          # FastAPI app factory (create_app), lifespan loading, /health and /predict
tests/prediction_api/
├── conftest.py      # Trains a tiny model into a tmp dir and builds TestClients
├── test_predictor.py
└── test_api.py
```

## Code Style
Same as `ml-pipeline`: type-annotated functions, short docstrings, pure logic (`predictor.py`)
separated from HTTP wiring (`main.py`). Endpoints are sync `def` so scikit-learn inference runs in
FastAPI's threadpool and does not block the event loop.

## Testing Strategy
- **Predictor unit tests:** loads artifacts produced by `train_and_evaluate` on a tiny synthetic fixture;
  prediction label is one of the model classes, probabilities sum to 1, confidence equals the max
  probability, explanation has `keywords`/`cues`/`summary`; missing artifacts raise `ArtifactsNotFoundError`.
- **API tests (`TestClient`):** `/health` 200 with `model_loaded: true`; `/predict` 200 with the full
  contract; 422 for empty, whitespace-only, missing, and over-length text; degraded app (empty models dir)
  → `/health` reports `model_loaded: false` and `/predict` returns 503.

## Boundaries
- **Always:** use `clean_text` from `ml_pipeline` before vectorizing; load artifacts once at startup
  (not per request); run `pytest` and `ruff check` before marking tasks done.
- **Ask first:** adding authentication, rate limiting, a database, or Docker; changing the response
  contract once `telegram-bot` depends on it.
- **Never:** retrain or fit anything inside the API; log full message text (user privacy); commit
  model `.joblib` files or secrets.

## Success Criteria
- `uv run uvicorn src.prediction_api.main:app` starts cleanly with or without artifacts present.
- `/health` returns 200; `/predict` returns a valid 3-class JSON response with explanation.
- `uv run pytest tests/prediction_api -v` passes; `ruff check` reports zero issues.

## Out of Scope (Deferred)
- Batch prediction endpoint, auth/API keys, rate limiting, request logging to a database, Docker.
- Hot-reloading a newly trained model without restarting the server.

## Open Questions
None for V1.
