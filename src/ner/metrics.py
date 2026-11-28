from __future__ import annotations

from collections.abc import Sequence

from ner.labels import bio_to_spans, normalize_tag

ENTITY_TYPES = ["PER", "ORG", "LOC", "MISC"]


def prf1(correct: int, predicted: int, support: int) -> dict[str, float]:
    precision = correct / predicted if predicted else 0.0
    recall = correct / support if support else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "correct": float(correct),
        "predicted": float(predicted),
        "support": float(support),
    }


def evaluate_entities(
    gold_sequences: Sequence[Sequence[int | str]],
    pred_sequences: Sequence[Sequence[int | str]],
) -> dict[str, object]:
    if len(gold_sequences) != len(pred_sequences):
        raise ValueError("Gold and prediction sequence counts must match.")

    counts = {
        entity_type: {"correct": 0, "predicted": 0, "support": 0} for entity_type in ENTITY_TYPES
    }
    overall = {"correct": 0, "predicted": 0, "support": 0}

    for sentence_idx, (gold_tags, pred_tags) in enumerate(
        zip(gold_sequences, pred_sequences, strict=True)
    ):
        gold_spans = {
            (sentence_idx, entity_type, start, end)
            for entity_type, start, end in bio_to_spans(gold_tags)
        }
        pred_spans = {
            (sentence_idx, entity_type, start, end)
            for entity_type, start, end in bio_to_spans(pred_tags)
        }
        correct_spans = gold_spans & pred_spans

        overall["support"] += len(gold_spans)
        overall["predicted"] += len(pred_spans)
        overall["correct"] += len(correct_spans)

        for entity_type in ENTITY_TYPES:
            type_gold = {span for span in gold_spans if span[1] == entity_type}
            type_pred = {span for span in pred_spans if span[1] == entity_type}
            type_correct = type_gold & type_pred
            counts[entity_type]["support"] += len(type_gold)
            counts[entity_type]["predicted"] += len(type_pred)
            counts[entity_type]["correct"] += len(type_correct)

    per_type = {
        entity_type: prf1(
            correct=counts[entity_type]["correct"],
            predicted=counts[entity_type]["predicted"],
            support=counts[entity_type]["support"],
        )
        for entity_type in ENTITY_TYPES
    }

    return {
        "micro": prf1(
            correct=overall["correct"],
            predicted=overall["predicted"],
            support=overall["support"],
        ),
        "per_type": per_type,
    }


def compute_metrics(
    gold_sequences: Sequence[Sequence[int | str]],
    pred_sequences: Sequence[Sequence[int | str]],
) -> dict[str, object]:
    metrics = evaluate_entities(gold_sequences, pred_sequences)
    token_total = sum(len(tags) for tags in gold_sequences)
    token_correct = sum(
        int(normalize_tag(gold_tag) == normalize_tag(pred_tag))
        for gold_tags, pred_tags in zip(gold_sequences, pred_sequences, strict=True)
        for gold_tag, pred_tag in zip(gold_tags, pred_tags, strict=True)
    )
    metrics["token_accuracy"] = token_correct / token_total if token_total else 0.0
    metrics["num_sentences"] = len(gold_sequences)
    return metrics


def seqeval_scores(
    gold_sequences: Sequence[Sequence[int | str]],
    pred_sequences: Sequence[Sequence[int | str]],
) -> dict[str, float]:
    from seqeval.metrics import f1_score, precision_score, recall_score

    gold_labels = [[normalize_tag(tag) for tag in tags] for tags in gold_sequences]
    pred_labels = [[normalize_tag(tag) for tag in tags] for tags in pred_sequences]
    return {
        "precision": float(
            precision_score(gold_labels, pred_labels, average="micro", zero_division=0)
        ),
        "recall": float(recall_score(gold_labels, pred_labels, average="micro", zero_division=0)),
        "f1": float(f1_score(gold_labels, pred_labels, average="micro", zero_division=0)),
    }
