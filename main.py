"""Run the lightweight phishing email experiment."""

from __future__ import annotations

import argparse
import random

import numpy as np
import pandas as pd
import torch

from baseline import evaluate_baseline, train_baseline
from config import RANDOM_SEED, RESULTS_DIR
from data_utils import balance_training_data, load_dataset, prepare_dataset, split_dataset
from transformer_experiment import evaluate_deberta, train_deberta


def set_random_seed() -> None:
    """Seed the libraries used by the experiment."""

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def write_outputs(metrics: list[dict], training_log: list[dict]) -> None:
    """Write the minimum reproducible outputs."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    if training_log:
        pd.DataFrame(training_log).to_csv(RESULTS_DIR / "deberta_training_log.csv", index=False)


def run(mode: str) -> None:
    """Run baseline, DeBERTa, or both."""

    set_random_seed()
    raw_df = load_dataset()
    prepared_df = prepare_dataset(raw_df)
    train_df, val_df, test_df = split_dataset(prepared_df)

    metrics = []
    training_log = []

    if mode in {"baseline", "full"}:
        baseline_model = train_baseline(balance_training_data(train_df))
        metrics.append(evaluate_baseline(baseline_model, test_df))

    if mode in {"deberta", "full"}:
        model, tokenizer, device, threshold, training_log = train_deberta(train_df, val_df)
        metrics.append(evaluate_deberta(model, tokenizer, test_df, device, threshold))

    write_outputs(metrics, training_log)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(f"\nSaved: {RESULTS_DIR / 'model_comparison.csv'}")
    if training_log:
        print(f"Saved: {RESULTS_DIR / 'deberta_training_log.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight phishing experiment")
    parser.add_argument("--mode", choices=["full", "baseline", "deberta"], default="full")
    args = parser.parse_args()
    run(args.mode)


if __name__ == "__main__":
    main()
