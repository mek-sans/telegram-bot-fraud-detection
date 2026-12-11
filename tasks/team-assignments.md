# Team Task Assignments (Group 6)

> **Team Members (from Proposal):** Keng Puthearith, Son Nevaly, Sout Panhavon, Eng Vireaksathya  
> *(Assign or swap roles below as your team prefers.)*

| Member | Role / Module | Git Branch | Detailed Tasks | Files / Deliverables | Done Criteria |
|---|---|---|---|---|---|
| **Member 1**<br>(Keng Puthearith) | **ML Pipeline & Error Analysis** (`ml-pipeline`) | `feat/ml-error-analysis` | • Inspect misclassified `Spam` vs `Scam` examples from the test set<br>• Tune TF-IDF / classifier hyperparameters if needed<br>• Maintain `prepare_data`, `train`, and `explain` | `src/ml_pipeline/`<br>`models/model_metadata.json`<br>`models/evaluation_report.json` | `pytest tests/ml_pipeline -v` passes; macro F1 ≥ 0.85 (currently 0.9649) |
| **Member 2**<br>(Son Nevaly) | **Prediction API** (`prediction-api`) | `feat/prediction-api` | • Write `spec/SPEC-prediction-api.md`<br>• Build FastAPI app with `GET /health` and `POST /predict`<br>• Load `best_model.joblib` + `tfidf_vectorizer.joblib` and return `{label, confidence, explanation}`<br>• Write FastAPI `TestClient` tests | `src/prediction_api/`<br>`tests/prediction_api/`<br>`pyproject.toml` (`fastapi`, `uvicorn`) | `uvicorn` starts cleanly; `/health` returns 200; `/predict` returns valid 3-class JSON + explanation; tests pass |
| **Member 3**<br>(Sout Panhavon) | **Telegram Bot** (`telegram-bot`) | `feat/telegram-bot` | • Create bot via `@BotFather` and configure `.env` (`TELEGRAM_BOT_TOKEN`, never committed)<br>• Write `spec/SPEC-telegram-bot.md`<br>• Implement `/start`, `/help`, and forwarded/text message handler calling `/predict`<br>• Format user-friendly reply with class, confidence, and explanation | `src/telegram_bot/`<br>`tests/telegram_bot/`<br>`.env.example` | Bot responds to forwarded/text messages via `prediction-api` with formatted classification + explanation |
| **Member 4**<br>(Eng Vireaksathya) | **QA, Presentation & Evaluation** (`notebooks` & `tests`) | `feat/presentation-qa` | • Add team/API demo screenshots & final insights to presentation notebook<br>• Run end-to-end tests with real Spam, Scam, and Legitimate messages<br>• Measure bot response time (Proposal Step 5)<br>• Prepare final slides/report | `notebooks/project_presentation.ipynb`<br>`docs/` or `README.md` | Notebook runs top-to-bottom without errors; end-to-end test results & latency recorded for presentation |

## Shared Workflow for All Members
1. Clone the repo and run `uv sync`.
2. Download raw datasets per `data/raw/README.md` and run:
   ```bash
   uv run python -m src.ml_pipeline.prepare_data
   uv run python -m src.ml_pipeline.train
   ```
3. Create your branch from `main`: `git checkout -b <branch-name>`
4. Run `uv run pytest` and `uv run ruff check` before opening a Pull Request to `main`.
