# Capability Map: Telegram-Based Spam & Scam Detection Bot

| Module id | Responsibility | Depends on |
|---|---|---|
| `ml-pipeline` | Dataset ingestion & label normalization, NLP preprocessing, TF-IDF feature extraction, training & comparing Naive Bayes / Logistic Regression / SVM, evaluation metrics & presentation Jupyter notebook, and exporting the best model artifacts | — |
| `prediction-api` | FastAPI service that loads exported model artifacts and exposes `/health` and `/predict` (classification label, confidence score, and keyword + heuristic explanation) | `ml-pipeline` |
| `telegram-bot` | Telegram bot (`/start`, `/help`, forwarded/text message analysis) that calls `prediction-api` and formats detection results and explanations for users | `prediction-api` |

Build order: `ml-pipeline` → `prediction-api` → `telegram-bot`
