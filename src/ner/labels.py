from __future__ import annotations

from collections.abc import Sequence

LABEL_NAMES = [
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

LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_NAMES)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}

EntitySpan = tuple[str, int, int]


def normalize_tag(tag: int | str) -> str:
    if isinstance(tag, int):
        try:
            return ID_TO_LABEL[tag]
        except KeyError as exc:
            raise ValueError(f"Unknown tag id: {tag}") from exc

    if tag in LABEL_TO_ID:
        return tag

    if tag.isdigit():
        return normalize_tag(int(tag))

    raise ValueError(f"Unknown tag label: {tag}")


def bio_to_spans(tags: Sequence[int | str]) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    current_type: str | None = None
    start = 0

    for idx, tag in enumerate(tags):
        label = normalize_tag(tag)

        if label == "O":
            if current_type is not None:
                spans.append((current_type, start, idx))
                current_type = None
            continue

        prefix, separator, entity_type = label.partition("-")
        if separator != "-" or prefix not in {"B", "I"} or not entity_type:
            raise ValueError(f"Invalid BIO label: {label}")

        if prefix == "B" or current_type != entity_type:
            if current_type is not None:
                spans.append((current_type, start, idx))
            current_type = entity_type
            start = idx

    if current_type is not None:
        spans.append((current_type, start, len(tags)))

    return spans


def entity_text(tokens: Sequence[str], span: EntitySpan) -> str:
    _, start, end = span
    return " ".join(tokens[start:end])
