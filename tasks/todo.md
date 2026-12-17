# Tasks: `ml-pipeline` (V1)

- [x] Task: Scaffold project setup (`pyproject.toml`, `.gitignore`, `data/raw/README.md`)
  - Acceptance: `uv sync` resolves and installs dependencies cleanly; raw data instructions are documented.
  - Verify: `uv sync`
  - Files: `pyproject.toml`, `.gitignore`, `data/raw/README.md`

- [x] Task: Implement `config.py` and `preprocess.py`
  - Acceptance: `normalize_label` maps `ham`/`legitimate` → `Legitimate`, `spam` → `Spam`, `smishing`/`scam`/`phishing` → `Scam`; `clean_text` normalizes URLs, phone numbers, and whitespace.
  - Verify: `uv run pytest tests/ml_pipeline/test_preprocess.py -v`
  - Files: `src/ml_pipeline/__init__.py`, `src/ml_pipeline/config.py`, `src/ml_pipeline/preprocess.py`, `tests/ml_pipeline/test_preprocess.py`

- [x] Task: Implement `prepare_data.py`
  - Acceptance: Loads UCI + Mendeley CSV/TSV files, cleans text, deduplicates with priority `Scam` > `Spam` > `Legitimate`, writes stratified `train.csv` and `test.csv`.
  - Verify: `uv run pytest tests/ml_pipeline/test_prepare_data.py -v`
  - Files: `src/ml_pipeline/prepare_data.py`, `tests/ml_pipeline/test_prepare_data.py`

- [x] Task: Implement `explain.py` and `train.py`
  - Acceptance: Trains Naive Bayes, Logistic Regression, and Calibrated LinearSVC on TF-IDF; selects best by macro F1; exports `best_model.joblib`, `tfidf_vectorizer.joblib`, `model_metadata.json`, `evaluation_report.json`; `explain_prediction` returns top keywords + heuristic cues.
  - Verify: `uv run pytest tests/ml_pipeline/test_train.py -v`
  - Files: `src/ml_pipeline/explain.py`, `src/ml_pipeline/train.py`, `tests/ml_pipeline/test_train.py`

- [x] Task: Create `notebooks/project_presentation.ipynb`
  - Acceptance: Valid Jupyter notebook covering EDA, preprocessing, model comparison, confusion matrices, and sample predictions with explanations.
  - Verify: Notebook JSON structure valid and cells execute cleanly when data is present.
  - Files: `notebooks/project_presentation.ipynb`

- [x] Task: Run full test suite and linter
  - Acceptance: All `pytest` tests pass and `ruff check` reports zero issues.
  - Verify: `uv run pytest tests/ml_pipeline -v && uv run ruff check src/ml_pipeline tests/ml_pipeline`
  - Files: `src/ml_pipeline/*`, `tests/ml_pipeline/*`

# Tasks: `prediction-api` (V1)

See full spec: [SPEC-prediction-api.md](../spec/SPEC-prediction-api.md)

- [x] Task: Write `spec/SPEC-prediction-api.md` and add `fastapi`, `uvicorn[standard]`, `httpx2` (dev)
  - Acceptance: API contract (`/health`, `/predict`, error codes, env vars) documented; `uv sync` resolves.
  - Files: `spec/SPEC-prediction-api.md`, `pyproject.toml`, `uv.lock`

- [x] Task: Implement `predictor.py`, `schemas.py`, `config.py`, `main.py`
  - Acceptance: Artifacts load once at startup; missing artifacts → `/health` degraded + `/predict` 503; `/predict` returns label, confidence, probabilities, is_suspicious, explanation, model_name, inference_ms.
  - Verify: `uv run uvicorn src.prediction_api.main:app --port 8000` then `curl localhost:8000/health`
  - Files: `src/prediction_api/*`

- [x] Task: Write `TestClient` + predictor tests
  - Acceptance: Tests train a tiny real model via `train_and_evaluate`; cover happy path, 422 validation (empty/whitespace/too long/missing/non-string), and 503 degraded mode.
  - Verify: `uv run pytest tests/prediction_api -v && uv run ruff check src/prediction_api tests/prediction_api`
  - Files: `tests/prediction_api/*`

- [x] Task: Smoke-test against the real trained model (requires datasets in `data/raw/`)
  - Verify: `uv run python -m src.ml_pipeline.prepare_data && uv run python -m src.ml_pipeline.train`, start the API, `POST /predict` with real Spam / Scam / Legitimate examples.


# Tasks: `telegram-bot` (V1)

See full spec: [SPEC-telegram-bot.md](../spec/SPEC-telegram-bot.md)

- [x] Task: Add `python-telegram-bot`, `httpx`, `python-dotenv` and `.env.example`
  - Acceptance: `uv sync` resolves cleanly; `.env.example` documents all required env vars.
  - Files: `pyproject.toml`, `uv.lock`, `.env.example`

- [x] Task: Implement `config.py`, `api_client.py`, `formatter.py`
  - Acceptance: Settings load from `.env`/env vars; `PredictionAPIClient` handles `200`, `422`, `503`, and connection/timeout errors; formatter renders `Legitimate`, `Spam`, and `Scam` replies cleanly.
  - Files: `src/telegram_bot/__init__.py`, `src/telegram_bot/config.py`, `src/telegram_bot/api_client.py`, `src/telegram_bot/formatter.py`

- [x] Task: Implement `handlers.py` and `main.py`
  - Acceptance: `/start`, `/help`, text/caption messages, and unsupported media messages work; `main.py` runs `Application.run_polling()`.
  - Files: `src/telegram_bot/handlers.py`, `src/telegram_bot/main.py`

- [x] Task: Write unit tests and run full test + lint suite
  - Acceptance: `uv run pytest -v` and `uv run ruff check src tests` pass with 0 failures.
  - Files: `tests/telegram_bot/test_api_client.py`, `tests/telegram_bot/test_formatter.py`, `tests/telegram_bot/test_handlers.py`
