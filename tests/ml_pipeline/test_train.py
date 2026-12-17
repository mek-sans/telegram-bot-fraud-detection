"""Smoke tests for model training, artifact export, and prediction explanation."""

from pathlib import Path

import joblib
import pandas as pd

from src.ml_pipeline.explain import explain_prediction
from src.ml_pipeline.preprocess import clean_text
from src.ml_pipeline.train import train_and_evaluate


def test_train_and_evaluate_exports_artifacts_and_explains(tmp_path: Path) -> None:
    samples = [
        ("Legitimate", "Hey, are we still meeting at 3pm in the library?"),
        ("Legitimate", "Please bring your notebook to the lecture tomorrow."),
        ("Legitimate", "I just got home, talk to you later tonight."),
        ("Legitimate", "Can you share the assignment PDF in our group?"),
        ("Legitimate", "Lunch was great, thanks for inviting me today."),
        ("Legitimate", "Let me know once you arrive at the campus gate."),
        ("Spam", "FREE entry! Win a brand new phone by texting WIN now!"),
        ("Spam", "50% OFF weekend sale on all electronics! Shop today!"),
        ("Spam", "Limited time promo: get 200 bonus points on your card!"),
        ("Spam", "Exclusive deal: buy one coffee and get one free today!"),
        ("Spam", "Congratulations! Claim your store discount voucher now!"),
        ("Spam", "Flash sale starts tonight! Huge savings on every item!"),
        ("Scam", "URGENT: Your bank account is suspended. Verify PIN at http://evil.com"),
        ("Scam", "Confirm your OTP password immediately at http://phish.example.com"),
        ("Scam", "Security alert: your account is locked, login at http://bad.example.com"),
        ("Scam", "You won $5000 cash prize! Send bank details to claim reward."),
        ("Scam", "Final warning: verify your card PIN at http://fakebank.example.com"),
        ("Scam", "Action required: update your banking password at http://scam.example.com"),
    ]

    df = pd.DataFrame(
        [
            {"text": text, "clean_text": clean_text(text), "label": label, "source": "synthetic"}
            for label, text in samples
        ]
    )

    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    models_dir = tmp_path / "models"

    # Use 12 rows for train, 6 rows (2 per class) for test.
    train_df = df.groupby("label", group_keys=False).head(4)
    test_df = df.drop(train_df.index)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    summary = train_and_evaluate(train_path=train_path, test_path=test_path, models_dir=models_dir)

    assert summary["best_model"] in {
        "naive_bayes",
        "logistic_regression",
        "svm",
        "random_forest",
        "soft_voting_ensemble",
    }
    assert set(summary["results"]) == {
        "naive_bayes",
        "logistic_regression",
        "svm",
        "random_forest",
        "soft_voting_ensemble",
    }
    assert (models_dir / "best_model.joblib").exists()
    assert (models_dir / "tfidf_vectorizer.joblib").exists()
    assert (models_dir / "model_metadata.json").exists()
    assert (models_dir / "evaluation_report.json").exists()

    model = joblib.load(models_dir / "best_model.joblib")
    vectorizer = joblib.load(models_dir / "tfidf_vectorizer.joblib")

    test_msg = "URGENT! Verify your bank OTP at http://phish.example.com now!"
    x_vec = vectorizer.transform([clean_text(test_msg)])
    pred = str(model.predict(x_vec)[0])
    probs = model.predict_proba(x_vec)[0]

    assert pred in {"Legitimate", "Spam", "Scam"}
    assert abs(float(probs.sum()) - 1.0) < 1e-5

    explanation = explain_prediction(test_msg, vectorizer, model, pred)
    assert isinstance(explanation["keywords"], list)
    assert "Contains a link/URL" in explanation["cues"]
    assert isinstance(explanation["summary"], str) and len(explanation["summary"]) > 0
