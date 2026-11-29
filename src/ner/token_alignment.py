from __future__ import annotations

from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer(source: str, *, base_model: str | None = None) -> PreTrainedTokenizerBase:
    tokenizer_kwargs: dict[str, Any] = {}
    if "roberta" in (base_model or source).lower():
        tokenizer_kwargs["add_prefix_space"] = True
    return AutoTokenizer.from_pretrained(source, **tokenizer_kwargs)


def tokenize_and_align_labels(
    examples: dict[str, list[Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
    *,
    require_complete: bool = False,
) -> dict[str, list[Any]]:
    length_options = {} if require_complete else {"max_length": max_length}
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=not require_complete,
        **length_options,
    )

    aligned_labels: list[list[int]] = []
    tag_sequences = examples["ner_tags"]

    for batch_idx, tags in enumerate(tag_sequences):
        word_ids = tokenized.word_ids(batch_index=batch_idx)
        if require_complete:
            if len(word_ids) > max_length:
                raise ValueError(
                    f"A sentence needs {len(word_ids)} subwords including special tokens, "
                    f"but data.max_length is {max_length}. Increase the configured length "
                    "within the model limit before scoring."
                )
            represented = list(dict.fromkeys(index for index in word_ids if index is not None))
            if represented != list(range(len(tags))):
                raise ValueError("The tokenizer did not preserve all labeled words in order.")
        previous_word_idx: int | None = None
        labels: list[int] = []

        for word_idx in word_ids:
            if word_idx is None:
                labels.append(-100)
            elif word_idx != previous_word_idx:
                labels.append(tags[word_idx])
            else:
                labels.append(-100)
            previous_word_idx = word_idx

        aligned_labels.append(labels)

    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "labels": aligned_labels,
    }


def restore_word_labels(
    word_ids: list[int | None],
    token_labels: list[int],
    num_words: int | None = None,
) -> list[int]:
    if len(word_ids) != len(token_labels):
        raise ValueError("word_ids and token_labels must have the same length.")

    valid_word_ids = [word_id for word_id in word_ids if word_id is not None]
    if num_words is None:
        if not valid_word_ids:
            return []
        num_words = max(valid_word_ids) + 1

    word_labels = [-100] * num_words
    for word_id, token_label in zip(word_ids, token_labels, strict=True):
        if word_id is not None and word_labels[word_id] == -100:
            word_labels[word_id] = token_label

    return word_labels
