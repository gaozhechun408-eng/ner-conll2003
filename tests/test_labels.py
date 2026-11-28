import pytest

from ner.labels import LABEL_NAMES, LABEL_TO_ID, bio_to_spans, entity_text


def ids(labels: list[str]) -> list[int]:
    return [LABEL_TO_ID[label] for label in labels]


def test_label_order_matches_conll2003():
    assert LABEL_NAMES == [
        "O",
        "B-PER",
        "I-PER",
        "B-ORG",
        "I-ORG",
        "B-LOC",
        "I-LOC",
        "B-MISC",
        "I-MISC",
    ]


def test_bio_to_spans_with_ids():
    tags = ids(["O", "B-PER", "I-PER", "O", "B-ORG", "O"])
    assert bio_to_spans(tags) == [("PER", 1, 3), ("ORG", 4, 5)]


def test_adjacent_entities_of_same_type():
    tags = ids(["B-LOC", "B-LOC", "I-LOC"])
    assert bio_to_spans(tags) == [("LOC", 0, 1), ("LOC", 1, 3)]


def test_entity_reaching_end_of_sentence():
    tags = ids(["O", "B-MISC", "I-MISC"])
    assert bio_to_spans(tags) == [("MISC", 1, 3)]


def test_invalid_i_tag_starts_recovery_span():
    tags = ids(["I-LOC", "I-LOC", "O"])
    assert bio_to_spans(tags) == [("LOC", 0, 2)]


def test_entity_text():
    tokens = ["City", "University", "of", "Hong", "Kong"]
    assert entity_text(tokens, ("ORG", 0, 5)) == "City University of Hong Kong"


def test_unknown_tag_raises():
    with pytest.raises(ValueError):
        bio_to_spans([99])
