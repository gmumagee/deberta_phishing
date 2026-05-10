"""Dataset loading, cleaning, splitting, and training-set balancing."""

from __future__ import annotations

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_PATH, LABEL_COLUMN, LABEL_MAPPING, RANDOM_SEED, TEXT_COLUMN


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    """Load the required CSV and keep only the experiment columns."""

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    dataframe = pd.read_csv(path)
    required = [TEXT_COLUMN, LABEL_COLUMN]
    missing = [column for column in required if column not in dataframe.columns]
    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}. Found columns: {list(dataframe.columns)}"
        )

    return dataframe[required].copy()


def clean_text(value: object) -> object:
    """Normalize email text for both TF-IDF and DeBERTa training."""

    if pd.isna(value):
        return pd.NA

    text = str(value).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else pd.NA


def prepare_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean text and map labels to 0=safe, 1=phishing."""

    prepared = dataframe.copy()
    prepared["email_text"] = prepared[TEXT_COLUMN].apply(clean_text)
    prepared = prepared.dropna(subset=["email_text"]).copy()
    prepared["label"] = prepared[LABEL_COLUMN].map(LABEL_MAPPING)

    if prepared["label"].isna().any():
        bad_labels = sorted(prepared.loc[prepared["label"].isna(), LABEL_COLUMN].dropna().unique())
        raise ValueError(
            f"Unexpected labels: {bad_labels}. Expected labels: {list(LABEL_MAPPING)}"
        )

    return prepared[["email_text", "label"]].reset_index(drop=True)


def split_dataset(dataframe: pd.DataFrame):
    """Create stratified train, validation, and test splits."""

    train_val_df, test_df = train_test_split(
        dataframe,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=dataframe["label"],
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=train_val_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def balance_training_data(train_df: pd.DataFrame) -> pd.DataFrame:
    """Randomly oversample the minority class in the baseline training split."""

    counts = train_df["label"].value_counts()
    if len(counts) < 2 or counts.nunique() == 1:
        return train_df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    majority_label = counts.idxmax()
    minority_label = counts.idxmin()
    majority_df = train_df[train_df["label"] == majority_label]
    minority_df = train_df[train_df["label"] == minority_label]
    minority_oversampled = minority_df.sample(
        n=int(counts.max()),
        replace=True,
        random_state=RANDOM_SEED,
    )
    balanced = pd.concat([majority_df, minority_oversampled], ignore_index=True)
    return balanced.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
