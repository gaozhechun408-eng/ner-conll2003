from __future__ import annotations

from collections import Counter
from typing import Any

from datasets import DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

from ner.labels import LABEL_NAMES, bio_to_spans

DATASET_NAME = "eriktks/conll2003"
DATASET_REVISION = "e8237f8875e4ecf7f60b07ae49691b85cf893410"
EXPECTED_SPLITS = {
    "train": 14041,
    "validation": 3250,
    "test": 3453,
}
ENTITY_TYPES = ["PER", "ORG", "LOC", "MISC"]


def load_conll2003(cache_dir: str | None = None) -> DatasetDict:
    files = {
        split: hf_hub_download(
            repo_id=DATASET_NAME,
            filename=f"conll2003/conll2003-{split}.parquet",
            repo_type="dataset",
            revision=DATASET_REVISION,
            cache_dir=cache_dir,
        )
        for split in EXPECTED_SPLITS
    }
    dataset = load_dataset("parquet", data_files=files, cache_dir=cache_dir)
    validate_dataset(dataset)
    return dataset


def validate_dataset(
    dataset: DatasetDict,
    expected_sizes: dict[str, int] | None = None,
) -> None:
    sizes = EXPECTED_SPLITS if expected_sizes is None else expected_sizes
    missing_splits = set(sizes) - set(dataset.keys())
    if missing_splits:
        raise ValueError(f"Missing dataset splits: {sorted(missing_splits)}")

    for split, expected_size in sizes.items():
        label_names = dataset[split].features["ner_tags"].feature.names
        if label_names != LABEL_NAMES:
            raise ValueError(f"Unexpected label order in {split}: {label_names}")
        if len(dataset[split]) != expected_size:
            raise ValueError(
                f"Unexpected {split} size: {len(dataset[split])}, expected {expected_size}"
            )

        rows = zip(dataset[split]["tokens"], dataset[split]["ner_tags"], strict=True)
        for row_idx, (tokens, tags) in enumerate(rows):
            if len(tokens) != len(tags):
                raise ValueError(
                    f"Token/label length mismatch in {split} row {row_idx}: "
                    f"{len(tokens)} != {len(tags)}"
                )


def dataset_stats(dataset: DatasetDict) -> dict[str, Any]:
    split_stats: dict[str, Any] = {}

    for split in ("train", "validation", "test"):
        lengths = [len(tokens) for tokens in dataset[split]["tokens"]]
        tag_counts: Counter[str] = Counter()
        entity_counts: Counter[str] = Counter()

        rows = zip(dataset[split]["tokens"], dataset[split]["ner_tags"], strict=True)
        for _, tags in rows:
            tag_counts.update(LABEL_NAMES[tag] for tag in tags)
            entity_counts.update(entity_type for entity_type, _, _ in bio_to_spans(tags))

        split_stats[split] = {
            "sentences": len(lengths),
            "tokens": sum(lengths),
            "min_length": min(lengths),
            "mean_length": round(sum(lengths) / len(lengths), 4),
            "max_length": max(lengths),
            "over_128": sum(length > 128 for length in lengths),
            "entities": sum(entity_counts.values()),
            "entity_counts": {
                entity_type: entity_counts.get(entity_type, 0) for entity_type in ENTITY_TYPES
            },
            "tag_counts": {label: tag_counts.get(label, 0) for label in LABEL_NAMES},
        }

    return {
        "dataset": DATASET_NAME,
        "revision": DATASET_REVISION,
        "labels": LABEL_NAMES,
        "splits": split_stats,
    }
