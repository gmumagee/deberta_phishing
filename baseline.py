"""TF-IDF + Logistic Regression baseline."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from config import RANDOM_SEED


def train_baseline(train_df: pd.DataFrame):
    """Train the lightweight traditional ML baseline."""

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(stop_words="english", max_features=20000)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )
    model.fit(train_df["email_text"], train_df["label"])
    return model


def evaluate_baseline(model, test_df: pd.DataFrame) -> dict:
    """Return the core test metrics for the baseline."""

    labels = test_df["label"]
    predictions = model.predict(test_df["email_text"])
    return {
        "model": "TF-IDF + Logistic Regression",
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
    }
