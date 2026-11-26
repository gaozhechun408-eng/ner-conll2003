import pytest

from ner.token_alignment import (
    load_tokenizer,
    restore_word_labels,
    tokenize_and_align_labels,
)


@pytest.fixture(scope="module", params=["bert-base-cased", "roberta-base"])
def tokenizer(request):
    return load_tokenizer(request.param)


def test_each_word_gets_exactly_one_label(tokenizer):
    words = ["internationalization", "at", "City", "University"]
    tags = [0, 0, 3, 4]
    encoded = tokenize_and_align_labels(
        {"tokens": [words], "ner_tags": [tags]},
        tokenizer=tokenizer,
    )
    labels = encoded["labels"][0]
    word_ids = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=128,
    ).word_ids()

    assert len(labels) == len(word_ids)
    assert any(word_ids.count(idx) > 1 for idx in range(len(words)))

    for word_idx, expected_tag in enumerate(tags):
        positions = [pos for pos, current_id in enumerate(word_ids) if current_id == word_idx]
        assert positions
        assert labels[positions[0]] == expected_tag
        assert all(labels[pos] == -100 for pos in positions[1:])

    special_positions = [pos for pos, word_id in enumerate(word_ids) if word_id is None]
    assert all(labels[pos] == -100 for pos in special_positions)


def test_restore_one_label_per_word(tokenizer):
    words = ["internationalization", "at", "City", "University"]
    word_ids = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=128,
    ).word_ids()
    token_predictions = [0] * len(word_ids)
    token_predictions[next(pos for pos, word_id in enumerate(word_ids) if word_id == 2)] = 3
    token_predictions[next(pos for pos, word_id in enumerate(word_ids) if word_id == 3)] = 4

    restored = restore_word_labels(word_ids, token_predictions, num_words=len(words))

    assert restored == [0, 0, 3, 4]


def test_restore_handles_missing_words():
    restored = restore_word_labels([None, 0, 0, None], [9, 2, 2, 9], num_words=3)
    assert restored == [2, -100, -100]


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        restore_word_labels([0, 1], [2])
