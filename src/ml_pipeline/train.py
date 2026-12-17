"""Train, tune (CV), and compare ML models + ensembles on TF-IDF features."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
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


def _tune_with_cv(
    estimator: Any,
    param_grid: dict[str, list[Any]],
    x_train: Any,
    y_train: pd.Series,
    cv_splits: int,
    random_state: int = RANDOM_STATE,
) -> tuple[Any, dict[str, Any]]:
    """Run StratifiedKFold GridSearchCV on training data only; return best estimator & params."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    return search.best_estimator_, dict(search.best_params_)


def build_models(
    x_train: Any,
    y_train: pd.Series,
    min_class_count: int,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Train/tune candidate classifiers (NB, LogReg, SVM, Random Forest, Soft Voting)."""
    cv_folds = max(2, min(3, min_class_count))
    use_grid_search = len(y_train) >= 30 and min_class_count >= 3
    best_params: dict[str, dict[str, Any]] = {}

    nb = MultinomialNB().fit(x_train, y_train)

    lr_base = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    if use_grid_search:
        lr, best_params["logistic_regression"] = _tune_with_cv(
            lr_base, {"C": [0.5, 1.0, 2.0]}, x_train, y_train, cv_folds, random_state
        )
    else:
        lr = lr_base.fit(x_train, y_train)

    svm_base = CalibratedClassifierCV(
        LinearSVC(class_weight="balanced", random_state=random_state),
        cv=cv_folds,
    )
    if use_grid_search:
        svm, best_params["svm"] = _tune_with_cv(
            svm_base,
            {"estimator__C": [0.25, 0.5, 1.0, 2.0]},
            x_train,
            y_train,
            cv_folds,
            random_state,
        )
    else:
        svm = svm_base.fit(x_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    ).fit(x_train, y_train)

    # Fresh unfitted clones for VotingClassifier so it fits cleanly on x_train.
    lr_c = best_params.get("logistic_regression", {}).get("C", 1.0)
    svm_c = best_params.get("svm", {}).get("estimator__C", 1.0)
    ensemble = VotingClassifier(
        estimators=[
            ("nb", MultinomialNB()),
            (
                "lr",
                LogisticRegression(
                    C=lr_c,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
            (
                "svm",
                CalibratedClassifierCV(
                    LinearSVC(C=svm_c, class_weight="balanced", random_state=random_state),
                    cv=cv_folds,
                ),
            ),
        ],
        voting="soft",
    ).fit(x_train, y_train)

    fitted = {
        "naive_bayes": nb,
        "logistic_regression": lr,
        "svm": svm,
        "random_forest": rf,
        "soft_voting_ensemble": ensemble,
    }
    return fitted, best_params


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
    fitted_models, best_params = build_models(
        x_train=x_train,
        y_train=y_train,
        min_class_count=min_class_count,
    )

    results = {
        name: evaluate_model(clf, x_test, y_test)
        for name, clf in fitted_models.items()
    }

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
        "best_params": best_params,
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
        json.dumps(
            {"best_model": best_name, "best_params": best_params, "models": results},
            indent=2,
        ),
        encoding="utf-8",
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
