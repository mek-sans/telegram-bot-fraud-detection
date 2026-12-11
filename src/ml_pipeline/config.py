"""Configuration constants for the ML pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TRAIN_FILE = DATA_PROCESSED_DIR / "train.csv"
TEST_FILE = DATA_PROCESSED_DIR / "test.csv"

BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"
VECTORIZER_FILE = MODELS_DIR / "tfidf_vectorizer.joblib"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_FILE = MODELS_DIR / "evaluation_report.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

CANONICAL_LABELS: tuple[str, ...] = ("Legitimate", "Spam", "Scam")

# Higher value wins when the same normalized message has conflicting labels across datasets.
LABEL_PRIORITY: dict[str, int] = {
    "Scam": 3,
    "Spam": 2,
    "Legitimate": 1,
}

TFIDF_CONFIG: dict[str, object] = {
    "ngram_range": (1, 2),
    "max_features": 20000,
    "min_df": 2,
    "sublinear_tf": True,
}
