from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from ner.labels import EntitySpan, bio_to_spans, entity_text
from ner.metrics import evaluate_entities

ERROR_CATEGORIES = ["boundary", "type_confusion", "missed", "spurious"]


def spans_overlap(left: EntitySpan, right: EntitySpan) -> bool:
    _, left_start, left_end = left
    _, right_start, right_end = right
    return max(left_start, right_start) < min(left_end, right_end)


def overlap_size(left: EntitySpan, right: EntitySpan) -> int:
    if not spans_overlap(left, right):
        return 0
    return min(left[2], right[2]) - max(left[1], right[1])


def entity_record(tokens: Sequence[str], span: EntitySpan) -> dict[str, Any]:
    entity_type, start, end = span
    return {
        "type": entity_type,
        "start": start,
        "end": end,
        "text": entity_text(tokens, span),
    }


def categorize_sentence(
    tokens: Sequence[str],
    gold_tags: Sequence[int],
    pred_tags: Sequence[int],
) -> tuple[Counter[str], list[dict[str, Any]]]:
    if len(tokens) != len(gold_tags) or len(tokens) != len(pred_tags):
        raise ValueError("Tokens and tag sequences must have the same length.")

    gold_spans = set(bio_to_spans(gold_tags))
    pred_spans = set(bio_to_spans(pred_tags))
    unmatched_gold = gold_spans - pred_spans
    unmatched_pred = pred_spans - gold_spans
    counts: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []

    for gold in sorted(unmatched_gold):
        candidates = [
            pred
            for pred in unmatched_pred
            if pred[1] == gold[1] and pred[2] == gold[2] and pred[0] != gold[0]
        ]
        if not candidates:
            continue
        pred = min(candidates, key=lambda item: item[0])
        unmatched_gold.remove(gold)
        unmatched_pred.remove(pred)
        counts["type_confusion"] += 1
        samples.append(
            {
                "category": "type_confusion",
                "tokens": list(tokens),
                "gold": entity_record(tokens, gold),
                "prediction": entity_record(tokens, pred),
            }
        )

    for gold in sorted(unmatched_gold):
        candidates = [
            pred for pred in unmatched_pred if pred[0] == gold[0] and spans_overlap(gold, pred)
        ]
        if not candidates:
            continue
        pred = max(candidates, key=lambda item: overlap_size(gold, item))
        unmatched_gold.remove(gold)
        unmatched_pred.remove(pred)
        counts["boundary"] += 1
        samples.append(
            {
                "category": "boundary",
                "tokens": list(tokens),
                "gold": entity_record(tokens, gold),
                "prediction": entity_record(tokens, pred),
            }
        )

    for gold in sorted(unmatched_gold):
        counts["missed"] += 1
        samples.append(
            {
                "category": "missed",
                "tokens": list(tokens),
                "gold": entity_record(tokens, gold),
                "prediction": None,
            }
        )

    for pred in sorted(unmatched_pred):
        counts["spurious"] += 1
        samples.append(
            {
                "category": "spurious",
                "tokens": list(tokens),
                "gold": None,
                "prediction": entity_record(tokens, pred),
            }
        )

    return counts, samples


def analyze_predictions(
    tokens_sequences: Sequence[Sequence[str]],
    gold_sequences: Sequence[Sequence[int]],
    pred_sequences: Sequence[Sequence[int]],
    max_samples: int = 100,
) -> dict[str, Any]:
    if not (len(tokens_sequences) == len(gold_sequences) == len(pred_sequences)):
        raise ValueError("Sequence counts must match.")

    metrics = evaluate_entities(gold_sequences, pred_sequences)
    error_counts: Counter[str] = Counter()
    samples_by_category: dict[str, list[dict[str, Any]]] = {
        category: [] for category in ERROR_CATEGORIES
    }

    for tokens, gold_tags, pred_tags in zip(
        tokens_sequences, gold_sequences, pred_sequences, strict=True
    ):
        counts, samples = categorize_sentence(tokens, gold_tags, pred_tags)
        error_counts.update(counts)
        for sample in samples:
            category = sample["category"]
            if len(samples_by_category[category]) < max_samples:
                samples_by_category[category].append(sample)

    return {
        "metrics": metrics,
        "error_counts": {category: error_counts.get(category, 0) for category in ERROR_CATEGORIES},
        "total_errors": sum(error_counts.values()),
        "samples": samples_by_category,
    }
