import pytest

from ner.token_alignment import (
    load_tokenizer,
    restore_word_labels,
    tokenize_and_align_labels,
)


class StubEncoding(dict):
    def __init__(self, word_ids):
        super().__init__(input_ids=[[0] * len(word_ids)], attention_mask=[[1] * len(word_ids)])
        self._word_ids = word_ids

    def word_ids(self, batch_index):
        assert batch_index == 0
        return self._word_ids


def test_complete_alignment_scores_every_original_word():
    def tokenizer(_words, **options):
        assert options["truncation"] is False
        return StubEncoding([None, 0, 0, 1, None])

    encoded = tokenize_and_align_labels(
        {"tokens": [["Washington", "today"]], "ner_tags": [[5, 0]]},
        tokenizer=tokenizer,
        max_length=5,
        require_complete=True,
    )
    assert encoded["labels"] == [[-100, 5, -100, 0, -100]]


@pytest.mark.parametrize(
    ("word_ids", "max_length", "message"),
    [
        ([None, 0, 0, 1, None], 4, "needs 5 subwords"),
        ([None, 0, 0, None], 5, "did not preserve all labeled words"),
    ],
)
def test_complete_alignment_rejects_unscored_words(word_ids, max_length, message):
    with pytest.raises(ValueError, match=message):
        tokenize_and_align_labels(
            {"tokens": [["Washington", "today"]], "ner_tags": [[5, 0]]},
            tokenizer=lambda _words, **_options: StubEncoding(word_ids),
            max_length=max_length,
            require_complete=True,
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
