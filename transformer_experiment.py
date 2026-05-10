"""DeBERTa training and evaluation for the phishing experiment."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

from config import (
    BATCH_SIZE,
    CHUNK_AGGREGATION,
    CHUNK_LONG_EMAILS,
    CHUNK_STRIDE,
    DEBERTA_MODEL_DIR,
    EPOCHS,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    MAX_CHUNKS_PER_EMAIL,
    MAX_GRAD_NORM,
    MAX_LENGTH,
    MODEL_NAME,
    RANDOM_SEED,
    USE_GRADIENT_CHECKPOINTING,
    USE_MIXED_PRECISION,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)


class EmailDataset(Dataset):
    """Tokenized email chunks plus labels and original email ids."""

    def __init__(self, encodings, labels, email_indices=None):
        self.encodings = encodings
        self.labels = list(labels)
        self.email_indices = list(range(len(self.labels))) if email_indices is None else email_indices

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        item["email_index"] = torch.tensor(self.email_indices[index], dtype=torch.long)
        return item


def resolve_deberta_source() -> tuple[str, bool]:
    """Use the local DeBERTa checkpoint when present; otherwise use Hugging Face."""

    required = [DEBERTA_MODEL_DIR / "config.json", DEBERTA_MODEL_DIR / "tokenizer.json"]
    has_weights = any(
        (DEBERTA_MODEL_DIR / name).exists()
        for name in ["model.safetensors", "pytorch_model.bin"]
    )
    if DEBERTA_MODEL_DIR.exists() and all(path.exists() for path in required) and has_weights:
        return str(DEBERTA_MODEL_DIR), True
    return MODEL_NAME, False


def tokenized_dataset(texts, labels, tokenizer) -> EmailDataset:
    """Tokenize emails, optionally keeping capped overlapping chunks."""

    text_list = list(texts)
    label_list = list(labels)
    encodings = tokenizer(
        text_list,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        stride=CHUNK_STRIDE if CHUNK_LONG_EMAILS else 0,
        return_overflowing_tokens=CHUNK_LONG_EMAILS,
    )
    if not CHUNK_LONG_EMAILS:
        return EmailDataset(encodings, label_list)

    sample_mapping = encodings.pop("overflow_to_sample_mapping")
    kept_positions = []
    chunk_counts = {}
    chunk_labels = []
    email_indices = []

    for chunk_position, email_index in enumerate(sample_mapping):
        email_index = int(email_index)
        count = chunk_counts.get(email_index, 0)
        if MAX_CHUNKS_PER_EMAIL is not None and count >= MAX_CHUNKS_PER_EMAIL:
            continue
        chunk_counts[email_index] = count + 1
        kept_positions.append(chunk_position)
        chunk_labels.append(label_list[email_index])
        email_indices.append(email_index)

    filtered = {
        key: [values[position] for position in kept_positions]
        for key, values in encodings.items()
    }
    return EmailDataset(filtered, chunk_labels, email_indices)


def class_weights(labels, device: torch.device) -> torch.Tensor:
    """Compute inverse-frequency weights for binary classification."""

    counts = torch.bincount(torch.tensor(list(labels), dtype=torch.long), minlength=2).float()
    if torch.any(counts == 0):
        raise ValueError("Both classes must be present in the training split.")
    return (counts.sum() / (len(counts) * counts)).to(device)


def aggregate_probabilities(chunk_probabilities, email_indices, num_emails: int):
    """Aggregate chunk probabilities back to email probabilities."""

    grouped = [[] for _ in range(num_emails)]
    for probability, email_index in zip(chunk_probabilities, email_indices):
        grouped[int(email_index)].append(probability)

    aggregated = []
    for chunks in grouped:
        if not chunks:
            aggregated.append([1.0, 0.0])
            continue
        chunk_array = torch.tensor(chunks)
        if CHUNK_AGGREGATION == "mean":
            email_probability = chunk_array.mean(dim=0)
        elif CHUNK_AGGREGATION == "max":
            phishing_probability = chunk_array[:, 1].max()
            email_probability = torch.tensor([1.0 - phishing_probability, phishing_probability])
        else:
            raise ValueError("CHUNK_AGGREGATION must be 'max' or 'mean'.")
        aggregated.append(email_probability.tolist())
    return torch.tensor(aggregated)


def aggregate_single_email(chunk_probabilities):
    """Aggregate one email's chunk probabilities."""

    if not chunk_probabilities:
        return np.array([1.0, 0.0])
    probabilities = np.array(chunk_probabilities)
    if CHUNK_AGGREGATION == "mean":
        return probabilities.mean(axis=0)
    if CHUNK_AGGREGATION == "max":
        phishing_probability = probabilities[:, 1].max()
        return np.array([1.0 - phishing_probability, phishing_probability])
    raise ValueError("CHUNK_AGGREGATION must be 'max' or 'mean'.")


def choose_threshold(probabilities: torch.Tensor, labels) -> tuple[float, float]:
    """Choose the validation threshold that maximizes phishing F1."""

    best_threshold = 0.5
    best_f1 = -1.0
    label_list = list(labels)
    for index in range(1, 100):
        threshold = index / 100
        predictions = (probabilities[:, 1] >= threshold).long().tolist()
        score = f1_score(label_list, predictions, zero_division=0)
        if score > best_f1:
            best_threshold = threshold
            best_f1 = score
    return best_threshold, best_f1


def train_deberta(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Fine-tune DeBERTa and return the best validation-F1 checkpoint."""

    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source, local_only = resolve_deberta_source()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=2,
        local_files_only=local_only,
    ).to(device)

    if USE_GRADIENT_CHECKPOINTING and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    train_loader = DataLoader(
        tokenized_dataset(train_df["email_text"], train_df["label"], tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        tokenized_dataset(val_df["email_text"], val_df["label"], tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    optimizer_steps = max(
        (len(train_loader) + GRADIENT_ACCUMULATION_STEPS - 1)
        // GRADIENT_ACCUMULATION_STEPS,
        1,
    )
    total_steps = max(optimizer_steps * EPOCHS, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(train_df["label"], device))
    use_amp = bool(USE_MIXED_PRECISION and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_state = None
    best_f1 = -1.0
    best_threshold = 0.5
    training_log = []

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(
            tqdm(train_loader, desc=f"epoch {epoch + 1}/{EPOCHS}", leave=False),
            start=1,
        ):
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            batch.pop("email_index")

            with torch.amp.autocast("cuda", enabled=use_amp):
                raw_loss = loss_fn(model(**batch).logits, labels)
                loss = raw_loss / GRADIENT_ACCUMULATION_STEPS

            scaler.scale(loss).backward()
            if step % GRADIENT_ACCUMULATION_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_train_loss += raw_loss.item()

        val_loss, val_probabilities = validate_deberta(
            model,
            val_loader,
            len(val_df),
            loss_fn,
            device,
            use_amp,
        )
        threshold, val_f1 = choose_threshold(val_probabilities, val_df["label"])
        val_predictions = (val_probabilities[:, 1] >= threshold).long().tolist()

        training_log.append(
            {
                "epoch": epoch + 1,
                "train_loss": total_train_loss / max(len(train_loader), 1),
                "validation_loss": val_loss,
                "validation_accuracy": accuracy_score(val_df["label"], val_predictions),
                "validation_f1": val_f1,
                "phishing_threshold": threshold,
            }
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_threshold = threshold
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    DEBERTA_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DEBERTA_MODEL_DIR)
    tokenizer.save_pretrained(DEBERTA_MODEL_DIR)
    return model, tokenizer, device, best_threshold, training_log


def validate_deberta(model, val_loader, num_emails: int, loss_fn, device, use_amp: bool):
    """Run validation and return loss plus email-level probabilities."""

    model.eval()
    total_loss = 0.0
    chunk_probabilities = []
    email_indices = []

    with torch.no_grad():
        for batch in val_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            batch_email_indices = batch.pop("email_index")
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(**batch).logits
                total_loss += loss_fn(logits, labels).item()
            chunk_probabilities.extend(torch.softmax(logits, dim=1).cpu().tolist())
            email_indices.extend(batch_email_indices.cpu().tolist())

    probabilities = aggregate_probabilities(chunk_probabilities, email_indices, num_emails)
    return total_loss / max(len(val_loader), 1), probabilities


def predict_deberta_proba(model, tokenizer, texts, device) -> np.ndarray:
    """Predict email-level DeBERTa class probabilities."""

    model.eval()
    probabilities = []
    with torch.no_grad():
        for text in list(texts):
            encoded = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
                stride=CHUNK_STRIDE,
                return_overflowing_tokens=CHUNK_LONG_EMAILS,
                return_tensors="pt",
            )
            encoded.pop("overflow_to_sample_mapping", None)
            num_chunks = encoded["input_ids"].size(0)
            if CHUNK_LONG_EMAILS and MAX_CHUNKS_PER_EMAIL is not None:
                num_chunks = min(num_chunks, MAX_CHUNKS_PER_EMAIL)

            chunk_probabilities = []
            for start in range(0, num_chunks, BATCH_SIZE):
                batch = {
                    key: value[start : start + BATCH_SIZE].to(device)
                    for key, value in encoded.items()
                }
                logits = model(**batch).logits
                chunk_probabilities.extend(torch.softmax(logits, dim=1).cpu().numpy())

            probabilities.append(aggregate_single_email(chunk_probabilities))
    return np.array(probabilities)


def evaluate_deberta(model, tokenizer, test_df: pd.DataFrame, device, threshold: float) -> dict:
    """Return the core test metrics for DeBERTa."""

    probabilities = predict_deberta_proba(model, tokenizer, test_df["email_text"], device)
    predictions = (probabilities[:, 1] >= threshold).astype(int)
    labels = test_df["label"]
    return {
        "model": "DeBERTa",
        "phishing_threshold": threshold,
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
    }
