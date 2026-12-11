"""Dataset ingestion, label normalization, deduplication, and train/test splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.ml_pipeline.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    LABEL_PRIORITY,
    RANDOM_STATE,
    TEST_FILE,
    TEST_SIZE,
    TRAIN_FILE,
)
from src.ml_pipeline.preprocess import clean_text, normalize_label

_COLUMN_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("label", "text"),
    ("category", "message"),
    ("class", "message"),
    ("v1", "v2"),
    ("target", "text"),
)


def _detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Identify label and text column names from common dataset schemas."""
    lower_to_actual = {str(col).strip().lower(): col for col in df.columns}
    for label_key, text_key in _COLUMN_CANDIDATES:
        if label_key in lower_to_actual and text_key in lower_to_actual:
            return str(lower_to_actual[label_key]), str(lower_to_actual[text_key])
    if len(df.columns) >= 2:
        return str(df.columns[0]), str(df.columns[1])
    raise ValueError(f"Expected at least 2 columns, found: {list(df.columns)}")


def load_raw_file(path: Path) -> pd.DataFrame:
    """Load a single raw dataset file into standardized columns [text, label, source]."""
    suffix = path.suffix.lower()
    if path.name == "SMSSpamCollection" or suffix in {".tsv", ".txt"}:
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=["label", "text"],
            encoding="utf-8",
            encoding_errors="replace",
            on_bad_lines="skip",
        )
    elif suffix == ".csv":
        df = pd.read_csv(
            path,
            encoding="utf-8",
            encoding_errors="replace",
            on_bad_lines="skip",
        )
    else:
        raise ValueError(f"Unsupported dataset format: {path.name}")

    label_col, text_col = _detect_columns(df)
    standardized = pd.DataFrame(
        {
            "text": df[text_col].astype(str),
            "label": df[label_col].map(normalize_label),
            "source": path.name,
        }
    )
    return standardized


def merge_and_deduplicate(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Normalize text, drop invalid rows, and deduplicate with conflict priority."""
    if not frames:
        raise ValueError("No dataset frames provided to merge.")

    combined = pd.concat(frames, ignore_index=True)
    combined["clean_text"] = combined["text"].map(clean_text)
    combined = combined.dropna(subset=["label"])
    combined = combined[combined["clean_text"].str.len() > 0].copy()

    # Keep highest-severity label when identical normalized text appears across datasets.
    combined["_priority"] = combined["label"].map(LABEL_PRIORITY)
    combined = combined.sort_values(by="_priority", ascending=False, kind="mergesort")
    deduped = combined.drop_duplicates(subset=["clean_text"], keep="first").drop(
        columns=["_priority"]
    )
    return deduped.reset_index(drop=True)


def prepare_datasets(
    raw_dir: Path = DATA_RAW_DIR,
    output_dir: Path = DATA_PROCESSED_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all raw files, merge/deduplicate, and write stratified train/test splits."""
    raw_files = sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file()
        and (p.name == "SMSSpamCollection" or p.suffix.lower() in {".csv", ".tsv", ".txt"})
    )
    if not raw_files:
        raise FileNotFoundError(
            f"No dataset files found in {raw_dir}. "
            "See data/raw/README.md for download instructions."
        )

    frames = [load_raw_file(path) for path in raw_files]
    raw_total = sum(len(df) for df in frames)
    merged = merge_and_deduplicate(frames)

    train_df, test_df = train_test_split(
        merged,
        test_size=test_size,
        random_state=random_state,
        stratify=merged["label"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / TRAIN_FILE.name
    test_path = output_dir / TEST_FILE.name
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Loaded {len(raw_files)} file(s), {raw_total} raw rows -> {len(merged)} unique rows.")
    print("Class distribution (merged):")
    print(merged["label"].value_counts().to_string())
    print(f"Saved train ({len(train_df)}) -> {train_path}")
    print(f"Saved test  ({len(test_df)}) -> {test_path}")
    return train_df, test_df


if __name__ == "__main__":
    prepare_datasets()
