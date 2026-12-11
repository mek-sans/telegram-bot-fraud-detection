# Implementation Plan: `ml-pipeline` (V1)

See full spec: [SPEC-ml-pipeline.md](../spec/SPEC-ml-pipeline.md)

## Components & Build Order
1. **Project Setup:** `pyproject.toml`, `.gitignore`, `data/raw/README.md`
2. **Preprocessing & Config:** `src/ml_pipeline/config.py`, `src/ml_pipeline/preprocess.py`
3. **Data Preparation:** `src/ml_pipeline/prepare_data.py` (merge, normalize, deduplicate with `Scam` > `Spam` > `Legitimate`, stratified split)
4. **Training & Explanation:** `src/ml_pipeline/explain.py`, `src/ml_pipeline/train.py` (TF-IDF + Naive Bayes, Logistic Regression, Calibrated LinearSVC; export artifacts to `models/`)
5. **Tests:** `tests/ml_pipeline/test_preprocess.py`, `test_prepare_data.py`, `test_train.py`
6. **Presentation Notebook:** `notebooks/project_presentation.ipynb`

## Checkpoints
- Checkpoint 1: `uv sync` + `pytest tests/ml_pipeline/test_preprocess.py` + `test_prepare_data.py`
- Checkpoint 2: `pytest tests/ml_pipeline -v` + `ruff check`
- Checkpoint 3: Full dataset run (`prepare_data` + `train`) + notebook execution
