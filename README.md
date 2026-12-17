# Telegram-Based Spam & Scam Detection Bot

CADT · Fundamental of Machine Learning · Group 6

A Telegram bot that classifies forwarded messages as **Legitimate**, **Spam**, or **Scam** using
TF-IDF + classical ML (Naive Bayes, Logistic Regression, SVM), and explains why.

| Module | Folder | Status |
|---|---|---|
| ML pipeline (data, cleaning, training) | `src/ml_pipeline/` | Done |
| Prediction API (FastAPI) | `src/prediction_api/` | Done |
| Telegram bot | `src/telegram_bot/` | In progress |

Specs: [`spec/`](spec/) · Tasks: [`tasks/`](tasks/)

## Quick start

> The datasets and trained model files are **not in git** (see `.gitignore`).
> Every teammate trains the model locally once. It takes about 1 minute.

### 1. Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
# Arch: sudo pacman -S uv    macOS: brew install uv    Others: see the uv docs
git clone <repo-url>
cd telegram-bot-fraud-detection
uv sync
```

### 2. Download the datasets into `data/raw/`

Follow [`data/raw/README.md`](data/raw/README.md). You need 3 files:

```text
data/raw/SMSSpamCollection
data/raw/Dataset_10191.csv
data/raw/Dataset_5971.csv
```

### 3. Prepare the data and train

```bash
uv run python -m src.ml_pipeline.prepare_data   # clean + merge + split -> data/processed/
uv run python -m src.ml_pipeline.train          # train 3 models, keep the best -> models/
```

Expected output (the same on every machine, because of the fixed random seed):

```text
Loaded 3 file(s), 21734 raw rows -> 9239 unique rows.
...
  svm                  | acc=0.9756 | macro_f1=0.9649 | weighted_f1=0.9756 <-- BEST
```

You should now have `models/best_model.joblib` and `models/tfidf_vectorizer.joblib`.

> **Shortcut:** instead of steps 2–3, ask a teammate to send you those two `.joblib` files
> and put them in `models/`.

### 4. Run the prediction API

```bash
uv run uvicorn src.prediction_api.main:app --reload --port 8000
```

- Interactive docs: <http://127.0.0.1:8000/docs>
- Health check: `curl http://127.0.0.1:8000/health` should show `"model_loaded": true`
- Predict:

  ```bash
  curl -X POST http://127.0.0.1:8000/predict \
    -H 'Content-Type: application/json' \
    -d '{"text": "Your bank account has been suspended. Verify your PIN at http://secure-bank-login.com"}'
  ```

Full API contract: [`spec/SPEC-prediction-api.md`](spec/SPEC-prediction-api.md).

### 5. Run the Telegram bot locally

```bash
cp .env.example .env   # add your @BotFather token to TELEGRAM_BOT_TOKEN
uv run python -m src.telegram_bot.main
```

### 6. Run tests and lint

```bash
uv run pytest
uv run ruff check src tests
```

The tests train a tiny model of their own, so they pass even without the datasets.

## Deploy to Railway (24/7 Cloud Hosting)

`Dockerfile`, `railway.toml`, and `start.sh` run both `prediction-api` and `telegram-bot` together in one container:

1. Push your branch (and merge to `main`) so `models/best_model.joblib` and `models/tfidf_vectorizer.joblib` are on GitHub.
2. On [Railway](https://railway.app/), create a **New Project → Deploy from GitHub Repo** and select this repository.
3. In Railway **Variables**, add:
   - `TELEGRAM_BOT_TOKEN` = `<your-@BotFather-token>`
4. Railway builds `Dockerfile`, checks `/health`, and starts the Telegram bot automatically.
   *(Remember to stop your local bot terminal if running on Railway, so two instances don't poll the same token.)*

## Troubleshooting

| Problem | Fix |
|---|---|
| `/health` shows `"model_loaded": false`, `/predict` returns 503 | Run step 3, then restart the API |
| `prepare_data` fails with `No dataset files found` | Put the 3 files directly inside `data/raw/` (not in a subfolder) |
| `Loaded 2 file(s)` instead of 3, or a different row count | A file is missing or broken: unzip `Dataset_5971.zip` and check the hashes in `data/raw/README.md` |
| `uv: command not found` | Install uv (step 1) |

## Team

| Member | Part |
|---|---|
| Keng Puthearith | ML pipeline & error analysis |
| Son Nevaly | Prediction API |
| Sout Panhavon | Telegram bot |
| Eng Vireaksathya | QA, presentation & evaluation |
