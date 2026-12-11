"""Train and compare ML models on TF-IDF features and export the best artifacts."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.ml_pipeline.config import (
    CANONICAL_LABELS,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_FILE,
    TFIDF_CONFIG,
    TRAIN_FILE,
)


def build_models(min_class_count: int, random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Instantiate the three candidate classifiers from the project proposal."""
    cv_folds = max(2, min(3, min_class_count))
    return {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "svm": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=random_state),
            cv=cv_folds,
        ),
    }


def evaluate_model(
    model: Any,
    x_test: Any,
    y_test: pd.Series,
    labels: tuple[str, ...] = CANONICAL_LABELS,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted metrics, per-class report, and confusion matrix."""
    y_pred = model.predict(x_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(
        y_test, y_pred, labels=list(labels), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(labels)).tolist()

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": report,
        "confusion_matrix": {"labels": list(labels), "matrix": cm},
    }


def train_and_evaluate(
    train_path: Path = TRAIN_FILE,
    test_path: Path = TEST_FILE,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train all candidate models, compare on test set, and export best artifacts."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    tfidf_params = dict(TFIDF_CONFIG)
    if len(train_df) < 100:
        tfidf_params["min_df"] = 1

    vectorizer = TfidfVectorizer(**tfidf_params)
    x_train = vectorizer.fit_transform(train_df["clean_text"].astype(str))
    y_train = train_df["label"]
    x_test = vectorizer.transform(test_df["clean_text"].astype(str))
    y_test = test_df["label"]

    min_class_count = int(y_train.value_counts().min())
    candidates = build_models(min_class_count=min_class_count)

    results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Any] = {}

    for name, clf in candidates.items():
        clf.fit(x_train, y_train)
        fitted_models[name] = clf
        results[name] = evaluate_model(clf, x_test, y_test)

    best_name = max(results, key=lambda name: results[name]["macro_f1"])
    best_model = fitted_models[best_name]
    best_metrics = results[best_name]

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, models_dir / "best_model.joblib")
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.joblib")

    metadata = {
        "model_name": best_name,
        "classes": list(best_model.classes_),
        "metrics": {
            "accuracy": best_metrics["accuracy"],
            "macro_precision": best_metrics["macro_precision"],
            "macro_recall": best_metrics["macro_recall"],
            "macro_f1": best_metrics["macro_f1"],
            "weighted_f1": best_metrics["weighted_f1"],
        },
        "trained_at": datetime.now(UTC).isoformat(),
        "dataset_summary": {
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_class_counts": y_train.value_counts().to_dict(),
            "test_class_counts": y_test.value_counts().to_dict(),
        },
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (models_dir / "evaluation_report.json").write_text(
        json.dumps({"best_model": best_name, "models": results}, indent=2), encoding="utf-8"
    )

    print("Model Comparison (Test Set):")
    for name, metrics in results.items():
        marker = " <-- BEST" if name == best_name else ""
        print(
            f"  {name:20s} | acc={metrics['accuracy']:.4f} "
            f"| macro_f1={metrics['macro_f1']:.4f} "
            f"| weighted_f1={metrics['weighted_f1']:.4f}{marker}"
        )
    print(f"Saved artifacts to {models_dir}")
    return {"best_model": best_name, "metadata": metadata, "results": results}


if __name__ == "__main__":
    train_and_evaluate()
