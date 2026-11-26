import numpy as np
import pytest

from ner.transformer_eval import compute_transformer_metrics, valid_sequences


def one_hot_predictions(tags):
    logits = np.full((len(tags), 9), -5.0, dtype=np.float32)
    for idx, tag in enumerate(tags):
        logits[idx, tag] = 5.0
    return logits


def test_valid_sequences_removes_ignored_tokens():
    labels = np.array([[0, 1, 2, -100], [3, 4, -100, -100]])
    token_predictions = np.array([[0, 1, 2, 8], [3, 4, 0, 0]])
    gold, pred = valid_sequences(token_predictions, labels)
    assert gold == [[0, 1, 2], [3, 4]]
    assert pred == gold


def test_perfect_transformer_predictions():
    labels = np.array([[0, 1, 2, -100], [3, 4, -100, -100]])
    token_ids = [[0, 1, 2, 0], [3, 4, 0, 0]]
    logits = np.stack([one_hot_predictions(row) for row in token_ids])
    metrics = compute_transformer_metrics((logits, labels))
    assert metrics["f1"] == pytest.approx(1.0)


def test_entity_type_mismatch_is_not_a_match():
    labels = np.array([[3, 4, -100, -100]])
    predictions = np.stack([one_hot_predictions([5, 6, 0, 0])])
    metrics = compute_transformer_metrics((predictions, labels))
    assert metrics["f1"] == pytest.approx(0.0)
