from __future__ import annotations

import argparse
import json
from pathlib import Path

from ner.data import dataset_stats, load_conll2003


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and summarize CoNLL-2003.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/metrics/data_stats.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = str(args.cache_dir) if args.cache_dir is not None else None
    dataset = load_conll2003(cache_dir=cache_dir)
    stats = dataset_stats(dataset)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
