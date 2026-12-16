"""Shared fixtures: train a tiny real model once and expose API clients."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.ml_pipeline.preprocess import clean_text
from src.ml_pipeline.train import train_and_evaluate
from src.prediction_api.main import create_app

SAMPLES = [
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


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the real training pipeline on a tiny fixture and return the artifacts dir."""
    root = tmp_path_factory.mktemp("prediction_api")
    df = pd.DataFrame(
        [
            {"text": text, "clean_text": clean_text(text), "label": label, "source": "synthetic"}
            for label, text in SAMPLES
        ]
    )
    train_df = df.groupby("label", group_keys=False).head(4)
    test_df = df.drop(train_df.index)
    train_df.to_csv(root / "train.csv", index=False)
    test_df.to_csv(root / "test.csv", index=False)

    out = root / "models"
    train_and_evaluate(train_path=root / "train.csv", test_path=root / "test.csv", models_dir=out)
    return out


@pytest.fixture(scope="session")
def client(models_dir: Path) -> Iterator[TestClient]:
    with TestClient(create_app(models_dir=models_dir, max_text_length=200)) as test_client:
        yield test_client


@pytest.fixture()
def degraded_client(tmp_path: Path) -> Iterator[TestClient]:
    """API started with an empty models directory (no trained model)."""
    with TestClient(create_app(models_dir=tmp_path)) as test_client:
        yield test_client
