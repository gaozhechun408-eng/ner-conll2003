from types import SimpleNamespace

import torch

from ner.predict import extract_entities, predict_word_tags


class FakeEncoding(dict):
    def __init__(self, word_ids):
        super().__init__(
            input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7]]),
            attention_mask=torch.ones((1, 7), dtype=torch.long),
        )
        self._word_ids = word_ids

    def word_ids(self):
        return self._word_ids


class FakeTokenizer:
    def __call__(self, words, **kwargs):
        return FakeEncoding([None, 0, 0, 1, 2, 3, None])


class FakeModel:
    def __call__(self, **kwargs):
        logits = torch.zeros((1, 7, 9))
        token_tags = [0, 3, 0, 4, 0, 6, 0]
        for idx, tag in enumerate(token_tags):
            logits[0, idx, tag] = 10
        return SimpleNamespace(logits=logits)


def test_predict_word_tags_restores_word_level_labels():
    tags = predict_word_tags(
        FakeModel(), FakeTokenizer(), ["City", "University", "of", "Hong"], torch.device("cpu")
    )
    assert tags == [3, 4, 0, 6]


def test_extract_entities():
    entities = extract_entities(["City", "University", "of", "Hong", "Kong"], [3, 4, 4, 4, 4])
    assert entities == [
        {"type": "ORG", "start": 0, "end": 5, "text": "City University of Hong Kong"}
    ]
