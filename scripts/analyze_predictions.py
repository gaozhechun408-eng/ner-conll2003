from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ner.data import load_conll2003
from ner.error_analysis import analyze_predictions
from ner.labels import LABEL_TO_ID
from ner.transformer_eval import valid_sequences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze saved NER predictions.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", default=".cache/huggingface")
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument(
        "--allow-legacy-truncation",
        action="store_true",
        help="Analyze legacy Transformer predictions that cover only sentence prefixes.",
    )
    return parser.parse_args()


def load_transformer_predictions(path: Path, cache_dir: str, allow_legacy_truncation: bool = False):
    dataset = load_conll2003(cache_dir=cache_dir)
    tokens_sequences = [list(tokens) for tokens in dataset["test"]["tokens"]]
    with np.load(path) as arrays:
        gold_sequences, pred_sequences = valid_sequences(arrays["predictions"], arrays["labels"])

    if len(tokens_sequences) != len(gold_sequences):
        raise ValueError("Prediction count does not match the test split.")

    for index, (tokens, full_gold, gold, pred) in enumerate(
        zip(
            tokens_sequences,
            dataset["test"]["ner_tags"],
            gold_sequences,
            pred_sequences,
            strict=True,
        )
    ):
        if len(pred) != len(gold) or gold != list(full_gold[: len(gold)]):
            raise ValueError(f"Prediction or gold labels do not match test sentence {index}.")
        if len(gold) < len(full_gold) and not allow_legacy_truncation:
            raise ValueError(
                f"Prediction omits words in test sentence {index}. Re-evaluate with full "
                "coverage, or pass --allow-legacy-truncation to inspect historical results."
            )
        tokens_sequences[index] = tokens[: len(gold)]

    return tokens_sequences, gold_sequences, pred_sequences


def load_jsonl_predictions(path: Path):
    tokens_sequences = []
    gold_sequences = []
    pred_sequences = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            tokens_sequences.append(list(record["tokens"]))
            gold_sequences.append([LABEL_TO_ID[tag] for tag in record["gold_tags"]])
            pred_sequences.append([LABEL_TO_ID[tag] for tag in record["pred_tags"]])
    return tokens_sequences, gold_sequences, pred_sequences


def main() -> None:
    args = parse_args()
    if args.predictions.suffix == ".npz":
        tokens, gold, pred = load_transformer_predictions(
            args.predictions, args.cache_dir, args.allow_legacy_truncation
        )
    elif args.predictions.suffix == ".jsonl":
        tokens, gold, pred = load_jsonl_predictions(args.predictions)
    else:
        raise ValueError("Predictions must be a .npz or .jsonl file.")

    analysis = analyze_predictions(tokens, gold, pred, max_samples=args.max_samples)
    output = {
        "predictions_file": str(args.predictions),
        "num_sentences": len(tokens),
        "num_scored_words": sum(map(len, gold)),
        **analysis,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    summary = {
        "output": str(args.output),
        "num_sentences": len(tokens),
        "micro": analysis["metrics"]["micro"],
        "per_type": analysis["metrics"]["per_type"],
        "error_counts": analysis["error_counts"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
