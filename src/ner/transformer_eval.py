from __future__ import annotations

from typing import Any

import numpy as np

from ner.metrics import evaluate_entities


def valid_sequences(
    token_predictions: np.ndarray,
    labels: np.ndarray,
) -> tuple[list[list[int]], list[list[int]]]:
    gold_sequences: list[list[int]] = []
    pred_sequences: list[list[int]] = []

    for row_predictions, row_labels in zip(token_predictions, labels, strict=True):
        valid_positions = row_labels != -100
        gold_sequences.append(row_labels[valid_positions].tolist())
        pred_sequences.append(row_predictions[valid_positions].tolist())

    return gold_sequences, pred_sequences


def compute_transformer_metrics(eval_prediction: Any) -> dict[str, float]:
    if hasattr(eval_prediction, "predictions"):
        logits = eval_prediction.predictions
        labels = eval_prediction.label_ids
    else:
        logits, labels = eval_prediction

    token_predictions = np.argmax(logits, axis=-1)
    gold_sequences, pred_sequences = valid_sequences(token_predictions, labels)
    metrics = evaluate_entities(gold_sequences, pred_sequences)["micro"]
    return {
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
    }
