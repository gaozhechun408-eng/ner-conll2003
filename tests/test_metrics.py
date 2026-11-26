import pytest

from ner.labels import LABEL_TO_ID
from ner.metrics import compute_metrics, evaluate_entities, seqeval_scores


def ids(labels: list[str]) -> list[int]:
    return [LABEL_TO_ID[label] for label in labels]


def test_perfect_predictions():
    tags = ids(["B-PER", "I-PER", "O", "B-ORG", "I-ORG"])
    metrics = evaluate_entities([tags], [tags])
    assert metrics["micro"]["precision"] == pytest.approx(1.0)
    assert metrics["micro"]["recall"] == pytest.approx(1.0)
    assert metrics["micro"]["f1"] == pytest.approx(1.0)
    assert metrics["micro"]["support"] == 2


def test_mixed_precision_and_recall():
    gold = ids(["B-PER", "I-PER", "O", "B-ORG", "I-ORG"])
    pred = ids(["B-PER", "I-PER", "O", "B-LOC", "I-LOC"])
    metrics = evaluate_entities([gold], [pred])
    assert metrics["micro"]["precision"] == pytest.approx(0.5)
    assert metrics["micro"]["recall"] == pytest.approx(0.5)
    assert metrics["micro"]["f1"] == pytest.approx(0.5)
    assert metrics["per_type"]["PER"]["f1"] == pytest.approx(1.0)
    assert metrics["per_type"]["ORG"]["support"] == 1
    assert metrics["per_type"]["LOC"]["predicted"] == 1


def test_boundary_error_is_not_a_match():
    gold = ids(["B-ORG", "I-ORG", "O"])
    pred = ids(["B-ORG", "O", "O"])
    metrics = evaluate_entities([gold], [pred])
    assert metrics["micro"]["correct"] == 0
    assert metrics["micro"]["f1"] == pytest.approx(0.0)


def test_string_labels_are_supported():
    gold = [["B-PER", "I-PER", "O"]]
    pred = [["B-PER", "I-PER", "O"]]
    metrics = evaluate_entities(gold, pred)
    assert metrics["micro"]["f1"] == pytest.approx(1.0)


def test_token_accuracy():
    gold = ids(["B-PER", "I-PER", "O", "O"])
    pred = ids(["B-PER", "I-PER", "O", "B-LOC"])
    metrics = compute_metrics([gold], [pred])
    assert metrics["token_accuracy"] == pytest.approx(0.75)
    assert metrics["num_sentences"] == 1


def test_seqeval_agreement():
    gold = ids(["B-PER", "I-PER", "O", "B-ORG", "I-ORG"])
    pred = ids(["B-PER", "I-PER", "O", "B-LOC", "I-LOC"])
    ours = evaluate_entities([gold], [pred])["micro"]
    reference = seqeval_scores([gold], [pred])
    assert ours["precision"] == pytest.approx(reference["precision"])
    assert ours["recall"] == pytest.approx(reference["recall"])
    assert ours["f1"] == pytest.approx(reference["f1"])


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate_entities([["O"]], [])
