# Spec: ML Pipeline (`ml-pipeline`) — V1

## Objective
Build a reproducible NLP and Machine Learning pipeline that ingests, cleans, and normalizes public SMS/spam/phishing datasets into three target classes (`Legitimate`, `Spam`, `Scam`), trains and compares Naive Bayes, Logistic Regression, and Support Vector Machine (SVM) models using TF-IDF features, evaluates them on accuracy, precision, recall, and F1-score, exports the best-performing model artifacts for `prediction-api`, and provides a presentation-ready Jupyter notebook summarizing the full workflow and results.

### User Stories / Acceptance Criteria
- As an ML developer, I can place raw datasets in `data/raw/` and run a single command to clean, deduplicate, normalize labels (`ham`/`legitimate` → `Legitimate`, `spam` → `Spam`, `smishing` → `Scam`), and produce a processed train/test split in `data/processed/`.
- As an ML developer, I can train and compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM (calibrated for probability estimates) on TF-IDF features, and inspect accuracy, macro/weighted precision, recall, F1-score, and confusion matrices.
- As the `prediction-api` module, I can load deterministic, versioned artifacts (`models/best_model.joblib`, `models/tfidf_vectorizer.joblib`, `models/model_metadata.json`) without needing to re-run training or import notebook code.
- As a presenter/student, I can open and run `notebooks/project_presentation.ipynb` to display dataset EDA, class distributions, preprocessing examples, model comparison charts, confusion matrices, and sample predictions with explanations.

## Tech Stack
- **Language:** Python 3.11+
- **Package Manager:** `uv` (with `pyproject.toml`)
- **ML & NLP:** `scikit-learn>=1.5`, `pandas>=2.2`, `numpy>=1.26`, `joblib>=1.4`
- **Visualization & Notebook:** `matplotlib>=3.9`, `seaborn>=0.13`, `jupyter>=1.0`, `ipykernel>=6.29`
- **Testing & Linting:** `pytest>=8.0`, `ruff>=0.6`

## Commands
```bash
# Environment setup
uv sync

# Data preparation (merge raw datasets, deduplicate, resolve conflicts, normalize labels, split)
uv run python -m src.ml_pipeline.prepare_data

# Train, evaluate, compare models, and export best artifacts
uv run python -m src.ml_pipeline.train

# Run tests
uv run pytest tests/ml_pipeline -v

# Lint and format check
uv run ruff check src/ml_pipeline tests/ml_pipeline
```

## Project Structure
```text
/home/meksans/Documents/CADT-Y4/ML/Project/
├── pyproject.toml
├── data/
│   ├── raw/                     # Downloaded datasets (UCI SMS Spam, Mendeley SMS Phishing, Balanced Spam & Smishing)
│   └── processed/               # Cleaned train.csv and test.csv (gitignored if large)
├── models/                      # Exported model artifacts (best_model.joblib, tfidf_vectorizer.joblib, model_metadata.json, evaluation_report.json)
├── notebooks/
│   └── project_presentation.ipynb  # Presentation notebook: EDA, preprocessing, model comparison, confusion matrices, sample predictions
├── spec/
│   ├── capability-map.md
│   └── SPEC-ml-pipeline.md
├── src/
│   └── ml_pipeline/
│       ├── __init__.py
│       ├── config.py            # Paths, canonical labels, random seed, hyperparameters
│       ├── preprocess.py        # Text cleaning, URL/number token normalization, label mapping
│       ├── prepare_data.py      # Dataset loading, merging/deduplication, stratified split
│       ├── train.py             # TF-IDF + NB / LogReg / SVM training, evaluation, artifact export
│       └── explain.py           # Shared keyword-contribution & heuristic indicator extraction
└── tests/
    └── ml_pipeline/
        ├── test_preprocess.py
        ├── test_prepare_data.py
        └── test_train.py
```

## Code Style
- Type-annotated Python functions with concise docstrings explaining non-obvious behavior.
- Pure, testable preprocessing and feature functions separated from CLI/file I/O entrypoints.
- Deterministic random state (`RANDOM_STATE = 42`) across splits and models.

Example:
```python
import re

CANONICAL_LABELS = ("Legitimate", "Spam", "Scam")

LABEL_MAP: dict[str, str] = {
    "ham": "Legitimate",
    "legitimate": "Legitimate",
    "normal": "Legitimate",
    "spam": "Spam",
    "smishing": "Scam",
    "scam": "Scam",
    "phishing": "Scam",
}


def clean_text(text: str) -> str:
    """Normalize message text while preserving URL/currency cues as tokens."""
    text = text.strip().lower()
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
```

## Testing Strategy
- **Framework:** `pytest`
- **Locations:** `tests/ml_pipeline/`
- **Levels:**
  - **Unit tests (`test_preprocess.py`):** Verify label normalization (`ham`/`legitimate` → `Legitimate`, `smishing` → `Scam`, `spam` → `Spam`), text cleaning, URL token preservation, and empty/invalid input handling.
  - **Data pipeline tests (`test_prepare_data.py`):** Verify deduplication, missing-value dropping, and stratified train/test splitting on small synthetic fixtures.
  - **Training smoke tests (`test_train.py`):** Verify all 3 models train on a tiny synthetic fixture, produce valid metrics (`accuracy`, `precision`, `recall`, `f1`), and export loadable `best_model.joblib`, `tfidf_vectorizer.joblib`, and `model_metadata.json`.

## Boundaries
- **Always:**
  - Keep `RANDOM_STATE = 42` for reproducible splits and model training.
  - Fit `TfidfVectorizer` only on training data (never on test data) to prevent data leakage.
  - Deduplicate on normalized text *before* train/test splitting, and resolve label conflicts by priority (`Scam` > `Spam` > `Legitimate`).
  - Use `class_weight="balanced"` for Logistic Regression and Linear SVM if the merged dataset is imbalanced.
  - Run `pytest` and `ruff check` before marking any task done.
- **Ask first:**
  - Adding heavy deep-learning dependencies (e.g., `torch`, `transformers`) beyond `scikit-learn`.
  - Changing the canonical 3-class label schema (`Legitimate`, `Spam`, `Scam`).
- **Never:**
  - Commit raw/large binary datasets or secrets to version control.
  - Train on the test set or evaluate on training data as the final metric.
  - Remove or skip failing tests without approval.

## Artifact Interface Contract (for `prediction-api`)
`ml-pipeline` exports the following files into `models/`:
1. `tfidf_vectorizer.joblib` — fitted `TfidfVectorizer`.
2. `best_model.joblib` — fitted best classifier supporting `predict()` and `predict_proba()` (note: `LinearSVC` wrapped in `CalibratedClassifierCV` so probabilities are always available).
3. `model_metadata.json` — JSON containing `model_name`, `classes` (`["Legitimate", "Spam", "Scam"]`), `metrics` (`accuracy`, `macro_f1`, `weighted_f1`, per-class precision/recall/f1), `trained_at`, and `dataset_summary`.

## Success Criteria
- `prepare_data` ingests all available raw datasets in `data/raw/` (supporting UCI SMS Spam Collection, Mendeley SMS Phishing, and Mendeley Balanced Spam & Smishing), maps all labels to `Legitimate`, `Spam`, or `Scam`, deduplicates on normalized text with conflict priority (`Scam` > `Spam` > `Legitimate`), and writes stratified `data/processed/train.csv` and `data/processed/test.csv`.
- A `data/raw/README.md` (and optional UCI fetch helper) documents exact download links and expected filenames so anyone on the team can populate `data/raw/`.
- `train` trains and compares Naive Bayes, Logistic Regression, and SVM on TF-IDF features, prints a comparison table, and selects the model with the highest macro F1-score (achieving >= 0.85 macro F1 on the 3-class test set).
- `models/best_model.joblib`, `models/tfidf_vectorizer.joblib`, and `models/model_metadata.json` are exported and load cleanly for inference.
- `notebooks/project_presentation.ipynb` runs end-to-end without errors and displays EDA, class balance, model comparison metrics, confusion matrices, and example predictions.
- `uv run pytest tests/ml_pipeline -v` passes all tests with 0 failures.

## Out of Scope (Deferred)
- **Khmer / multilingual text support:** Deferred to V2; V1 focuses on English SMS/scam datasets.
- **Deep learning / Transformer fine-tuning (BERT/RoBERTa):** Deferred to V2; V1 uses TF-IDF + classical ML as proposed.
- **Docker containerization & persistent database logging:** Explicitly excluded per user decision.

## Open Questions
None — all V1 decisions for `ml-pipeline` are resolved. Ready for human approval.
