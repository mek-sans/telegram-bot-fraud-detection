"""Tests for dataset ingestion, deduplication, and stratified splitting."""

from pathlib import Path

from src.ml_pipeline.prepare_data import prepare_datasets


def test_prepare_datasets_merges_deduplicates_and_resolves_conflicts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    raw_dir.mkdir()

    # Dataset 1: UCI tab-separated format (no header)
    uci_lines = [
        "ham\tHey are we still meeting for lunch today?",
        "ham\tPlease send me the class notes when free.",
        "ham\tI will call you after the lecture ends.",
        "spam\tWIN a free voucher now! Reply CLAIM to 80088.",
        "spam\tVerify your bank account at http://bad.example.com immediately!",
    ]
    (raw_dir / "SMSSpamCollection").write_text("\n".join(uci_lines), encoding="utf-8")

    # Dataset 2: CSV with header and overlapping message labeled smishing (Scam should win)
    csv_lines = [
        "LABEL,TEXT",
        "smishing,Verify your bank account at http://bad.example.com immediately!",
        "smishing,Your OTP code is requested at http://phish.example.com",
        "smishing,URGENT bank alert: confirm your PIN at http://scam.example.com",
        "spam,50% off weekend sale at MegaStore! Visit our shop.",
        "spam,Limited time promo: buy 1 get 1 free pizza today!",
        "legitimate,Happy birthday! Hope you have a wonderful day.",
        "legitimate,Don't forget to bring your laptop tomorrow.",
    ]
    (raw_dir / "sms_phishing.csv").write_text("\n".join(csv_lines), encoding="utf-8")

    train_df, test_df = prepare_datasets(raw_dir=raw_dir, output_dir=out_dir, test_size=0.3)

    assert (out_dir / "train.csv").exists()
    assert (out_dir / "test.csv").exists()

    combined = set(train_df["clean_text"]).union(set(test_df["clean_text"]))
    # Overlapping message must not leak across train and test.
    assert len(train_df) + len(test_df) == len(combined)

    # Conflict resolution: the overlapping bank-verify message must be Scam, not Spam.
    all_rows = train_df.merge(test_df, how="outer")
    matched = all_rows[all_rows["text"].str.contains("Verify your bank account")]
    assert len(matched) == 1
    assert matched.iloc[0]["label"] == "Scam"
