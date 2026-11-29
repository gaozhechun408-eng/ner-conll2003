from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = [
    ("BiLSTM-CRF", "bilstm_crf_seed42"),
    ("BERT-base", "bert_base_seed42"),
    ("RoBERTa-base", "roberta_base_seed42"),
]
ENTITY_TYPES = ["PER", "ORG", "LOC", "MISC"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_summary(metrics: dict, analysis: dict) -> dict[str, float]:
    micro = analysis["metrics"]["micro"]
    per_type = analysis["metrics"]["per_type"]
    row = {
        "precision": float(micro["precision"]),
        "recall": float(micro["recall"]),
        "f1": float(micro["f1"]),
    }
    for entity_type in ENTITY_TYPES:
        row[entity_type] = float(per_type[entity_type]["f1"])
    for category, count in analysis["error_counts"].items():
        row[f"error_{category}"] = float(count)
    return row


def main() -> None:
    metrics_dir = Path("results/metrics")
    analysis_dir = Path("results/analysis")
    figure_dir = Path("results/figures")
    figure_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for display_name, run_name in MODELS:
        metrics = load_json(metrics_dir / f"{run_name}.json")
        analysis = load_json(analysis_dir / f"{run_name}.json")
        rows.append({"model": display_name, **extract_summary(metrics, analysis)})

    csv_path = metrics_dir / "model_comparison.csv"
    fieldnames = list(rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    markdown_lines = [
        "| Model | Precision | Recall | F1 | PER | ORG | LOC | MISC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown_lines.append(
            f"| {row['model']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['PER']:.4f} | {row['ORG']:.4f} | {row['LOC']:.4f} | {row['MISC']:.4f} |"
        )
    (metrics_dir / "model_comparison.md").write_text(
        "\n".join(markdown_lines) + "\n", encoding="utf-8"
    )

    labels = ["Overall", *ENTITY_TYPES]
    x = np.arange(len(labels))
    width = 0.24
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    plt.figure(figsize=(9, 5))
    for index, (row, color) in enumerate(zip(rows, colors, strict=True)):
        values = [row["f1"], *(row[entity_type] for entity_type in ENTITY_TYPES)]
        plt.bar(x + (index - 1) * width, values, width, label=row["model"], color=color)

    plt.xticks(x, labels)
    plt.ylim(0.0, 1.04)
    plt.grid(axis="y", alpha=0.22)
    plt.gca().set_axisbelow(True)
    plt.ylabel("Entity-level F1")
    plt.title("CoNLL-2003 Test Performance")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figure_dir / "model_comparison.png", dpi=300)
    plt.close()
    print((metrics_dir / "model_comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
