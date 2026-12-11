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
