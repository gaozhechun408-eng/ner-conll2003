import torch

from ner.baseline_data import (
    PAD_ID,
    PAD_TOKEN,
    UNK_ID,
    UNK_TOKEN,
    NERDataset,
    Vocabulary,
    collate_batch,
)


class FakeDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def test_vocabulary_builds_special_tokens_and_encodes():
    vocabulary = Vocabulary.build([["EU", "rejects", "EU"]])
    assert vocabulary.token_to_id[PAD_TOKEN] == PAD_ID
    assert vocabulary.token_to_id[UNK_TOKEN] == UNK_ID
    assert vocabulary.encode(["EU", "missing"]) == [2, UNK_ID]


def test_vocabulary_round_trip(tmp_path):
    vocabulary = Vocabulary.build([["EU", "rejects", "the", "call"]])
    path = tmp_path / "vocab.json"
    vocabulary.save(path)
    loaded = Vocabulary.load(path)
    assert loaded.token_to_id == vocabulary.token_to_id


def test_dataset_returns_tensors():
    dataset = FakeDataset(
        [
            {
                "tokens": ["EU", "rejects", "OOV"],
                "ner_tags": [3, 0, 0],
            }
        ]
    )
    vocabulary = Vocabulary.build([["EU", "rejects"]])
    item = NERDataset(dataset, vocabulary)[0]
    assert item["input_ids"].dtype == torch.long
    assert item["attention_mask"].tolist() == [1, 1, 1]
    assert item["tags"].tolist() == [3, 0, 0]
    assert item["input_ids"][2].item() == UNK_ID


def test_collate_pads_dynamic_lengths():
    batch = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "attention_mask": torch.tensor([1, 1, 1]),
            "tags": torch.tensor([0, 1, 2]),
            "tokens": ["a", "b", "c"],
            "sentence_index": 0,
        },
        {
            "input_ids": torch.tensor([4, 5]),
            "attention_mask": torch.tensor([1, 1]),
            "tags": torch.tensor([3, 4]),
            "tokens": ["d", "e"],
            "sentence_index": 1,
        },
    ]
    padded = collate_batch(batch)
    assert padded["input_ids"].shape == (2, 3)
    assert padded["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert padded["tags"].tolist() == [[0, 1, 2], [3, 4, 0]]
