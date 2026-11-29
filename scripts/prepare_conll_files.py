"""Convert CoNLL-2003 English four-column files to sentence-level JSONL."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ner.labels import ID_TO_LABEL, LABEL_TO_ID

SPLIT_FILES = {"train": "eng.train", "validation": "eng.testa", "test": "eng.testb"}
EXPECTED_SENTENCES = {"train": 14041, "validation": 3250, "test": 3453}


def read_split(path: Path) -> list[dict]:
    rows = []
    document_id = 0
    tokens: list[str] = []
    tags: list[int] = []
    previous_tag = "O"

    def finish_sentence() -> None:
        if tokens:
            rows.append(
                {
                    "id": str(len(rows)),
                    "document_id": str(document_id),
                    "tokens": tokens.copy(),
                    "ner_tags": tags.copy(),
                }
            )
            tokens.clear()
            tags.clear()

    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            finish_sentence()
            previous_tag = "O"
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"{path}:{line_number} must contain four columns")
        token, _, _, tag = fields
        if token == "-DOCSTART-":
            finish_sentence()
            document_id += 1
            previous_tag = "O"
            continue
        if tag.startswith("I-") and previous_tag[2:] != tag[2:]:
            tag = f"B-{tag[2:]}"
        if tag not in LABEL_TO_ID:
            raise ValueError(f"{path}:{line_number} has an unknown tag {tag!r}")
        tokens.append(token)
        tags.append(LABEL_TO_ID[tag])
        previous_tag = tag

    finish_sentence()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    splits = {
        split: read_split(args.input_dir / filename) for split, filename in SPLIT_FILES.items()
    }
    for split, rows in splits.items():
        if len(rows) != EXPECTED_SENTENCES[split]:
            raise ValueError(f"Unexpected {split} sentence count: {len(rows)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, rows in splits.items():
        destination = args.output_dir / f"{split}.jsonl"
        with destination.open("w", encoding="utf-8", newline="\n") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        tag_counts = Counter(ID_TO_LABEL[tag] for row in rows for tag in row["ner_tags"])
        summary[split] = {
            "sentences": len(rows),
            "documents": len({row["document_id"] for row in rows}),
            "tokens": sum(tag_counts.values()),
            "tag_counts": dict(sorted(tag_counts.items())),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
