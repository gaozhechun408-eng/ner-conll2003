from __future__ import annotations

import argparse
import json
from pathlib import Path

import gensim.downloader as api
import torch

from ner.baseline_data import PAD_ID, PAD_TOKEN, UNK_ID, UNK_TOKEN, Vocabulary
from ner.data import load_conll2003


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a task vocabulary embedding matrix.")
    parser.add_argument("--model-name", default="glove-wiki-gigaword-100")
    parser.add_argument("--cache-dir", default=".cache/huggingface")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/embeddings/glove_wiki_100.pt")
    )
    return parser.parse_args()


def lookup_vector(model: object, token: str) -> object | None:
    if token in model:
        return model[token]
    lowered = token.lower()
    if lowered in model:
        return model[lowered]
    return None


def main() -> None:
    args = parse_args()
    dataset = load_conll2003(cache_dir=args.cache_dir)
    vocabulary = Vocabulary.build(dataset["train"]["tokens"])
    vectors = api.load(args.model_name)

    dimension = int(vectors.vector_size)
    generator = torch.Generator().manual_seed(args.seed)
    matrix = torch.randn(len(vocabulary), dimension, generator=generator) * 0.05
    matrix[PAD_ID].zero_()

    matched_vectors = []
    matched_tokens = 0
    for token, idx in vocabulary.token_to_id.items():
        if token in {PAD_TOKEN, UNK_TOKEN}:
            continue
        vector = lookup_vector(vectors, token)
        if vector is not None:
            matrix[idx] = torch.tensor(vector, dtype=torch.float32)
            matched_vectors.append(matrix[idx])
            matched_tokens += 1

    if matched_vectors:
        matrix[UNK_ID] = torch.stack(matched_vectors).mean(dim=0)

    total_tokens = len(vocabulary) - 2
    coverage = matched_tokens / total_tokens if total_tokens else 0.0
    payload = {
        "vectors": matrix,
        "vocabulary": vocabulary.to_dict(),
        "source": args.model_name,
        "dimension": dimension,
        "seed": args.seed,
        "coverage": coverage,
        "matched_tokens": matched_tokens,
        "total_tokens": total_tokens,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)

    summary = {
        "output": str(args.output),
        "source": args.model_name,
        "dimension": dimension,
        "seed": args.seed,
        "vocab_size": len(vocabulary),
        "matched_tokens": matched_tokens,
        "total_tokens": total_tokens,
        "coverage": coverage,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
