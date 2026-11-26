from ner.error_analysis import analyze_predictions, categorize_sentence
from ner.labels import LABEL_TO_ID
from ner.metrics import evaluate_entities


def ids(labels):
    return [LABEL_TO_ID[label] for label in labels]


def test_boundary_error():
    tokens = ["New", "York", "City"]
    gold = ids(["B-LOC", "I-LOC", "I-LOC"])
    pred = ids(["B-LOC", "I-LOC", "O"])
    counts, samples = categorize_sentence(tokens, gold, pred)
    assert counts["boundary"] == 1
    assert counts["missed"] == 0
    assert samples[0]["category"] == "boundary"


def test_type_confusion_takes_precedence():
    tokens = ["Apple", "announced"]
    gold = ids(["B-ORG", "O"])
    pred = ids(["B-PER", "O"])
    counts, samples = categorize_sentence(tokens, gold, pred)
    assert counts["type_confusion"] == 1
    assert counts["missed"] == 0
    assert counts["spurious"] == 0
    assert samples[0]["category"] == "type_confusion"


def test_missed_and_spurious():
    tokens = ["Apple", "in", "London"]
    gold = ids(["B-ORG", "O", "O"])
    pred = ids(["O", "O", "B-LOC"])
    counts, _ = categorize_sentence(tokens, gold, pred)
    assert counts["missed"] == 1
    assert counts["spurious"] == 1


def test_analyze_predictions_uses_same_metrics():
    tokens = [["New", "York"]]
    gold = [ids(["B-LOC", "I-LOC"])]
    pred = [ids(["B-LOC", "I-LOC"])]
    result = analyze_predictions(tokens, gold, pred)
    expected = evaluate_entities(gold, pred)
    assert result["metrics"] == expected
    assert result["total_errors"] == 0
