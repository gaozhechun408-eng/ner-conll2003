from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset as TorchDataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1


class IndexedDataset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> dict[str, Any]: ...


class Vocabulary:
    def __init__(self, token_to_id: dict[str, int]) -> None:
        if token_to_id.get(PAD_TOKEN) != PAD_ID:
            raise ValueError(f"{PAD_TOKEN} must map to {PAD_ID}.")
        if token_to_id.get(UNK_TOKEN) != UNK_ID:
            raise ValueError(f"{UNK_TOKEN} must map to {UNK_ID}.")
        self.token_to_id = token_to_id
        self.id_to_token = {idx: token for token, idx in token_to_id.items()}

    @classmethod
    def build(
        cls,
        token_batches: Iterable[Sequence[str]],
        min_freq: int = 1,
    ) -> Vocabulary:
        counts: Counter[str] = Counter()
        for tokens in token_batches:
            counts.update(tokens)

        token_to_id = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        ordered_tokens = sorted(
            ((token, count) for token, count in counts.items() if count >= min_freq),
            key=lambda item: (-item[1], item[0]),
        )
        for token, _ in ordered_tokens:
            token_to_id[token] = len(token_to_id)
        return cls(token_to_id)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        return [self.token_to_id.get(token, UNK_ID) for token in tokens]

    def to_dict(self) -> dict[str, int]:
        return dict(self.token_to_id)

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.token_to_id, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        token_to_id = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({str(token): int(idx) for token, idx in token_to_id.items()})


class NERDataset(TorchDataset):
    def __init__(
        self,
        dataset: IndexedDataset,
        vocabulary: Vocabulary,
        max_length: int | None = None,
    ) -> None:
        self.dataset = dataset
        self.vocabulary = vocabulary
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.dataset[index]
        tokens = list(row["tokens"])
        tags = list(row["ner_tags"])

        if self.max_length is not None and len(tokens) > self.max_length:
            tokens = tokens[: self.max_length]
            tags = tags[: self.max_length]

        input_ids = self.vocabulary.encode(tokens)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            "tags": torch.tensor(tags, dtype=torch.long),
            "tokens": tokens,
            "sentence_index": index,
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "input_ids": pad_sequence(
            [item["input_ids"] for item in batch],
            batch_first=True,
            padding_value=PAD_ID,
        ),
        "attention_mask": pad_sequence(
            [item["attention_mask"] for item in batch],
            batch_first=True,
            padding_value=0,
        ),
        "tags": pad_sequence(
            [item["tags"] for item in batch],
            batch_first=True,
            padding_value=0,
        ),
        "tokens": [item["tokens"] for item in batch],
        "sentence_indices": [item["sentence_index"] for item in batch],
    }
