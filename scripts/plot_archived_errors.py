from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.switch_backend("Agg")

RUNS = (
    ("BiLSTM-CRF", "bilstm_crf_seed42"),
    ("BERT-base", "bert_base_seed42"),
    ("RoBERTa-base", "roberta_base_seed42"),
)
ERRORS = (
    ("missed", "Missed", "#236785"),
    ("boundary", "Boundary", "#78568D"),
    ("type_confusion", "Type confusion", "#A64527"),
    ("spurious", "Spurious", "#4F765E"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the archived seed-42 error counts.")
    parser.add_argument("--analysis-dir", type=Path, default=Path("results/analysis"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/figures/archived_error_composition.png")
    )
    args = parser.parse_args()

    model_labels = []
    analyses = []
    for model, run in RUNS:
        path = args.analysis_dir / f"{run}.json"
        analysis = json.loads(path.read_text(encoding="utf-8"))
        support = int(analysis["metrics"]["micro"]["support"])
        model_labels.append(f"{model}\n{support:,} gold entities")
        analyses.append(analysis["error_counts"])

    fig, axis = plt.subplots(figsize=(9.6, 3.65))
    fig.subplots_adjust(left=0.18, right=0.96, top=0.83, bottom=0.30)
    fig.suptitle(
        "Error counts for archived neural runs", x=0.025, ha="left", fontsize=16, weight="bold"
    )
    y = np.arange(len(RUNS))
    offset = np.zeros(len(RUNS))
    for key, label, color in ERRORS:
        counts = np.asarray([analysis[key] for analysis in analyses])
        axis.barh(y, counts, height=0.53, left=offset, label=label, color=color)
        for row, center, count in zip(y, offset + counts / 2, counts, strict=True):
            axis.text(
                center,
                row,
                f"{count:,}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                weight="bold",
            )
        offset += counts

    axis.set_yticks(y, model_labels)
    axis.invert_yaxis()
    axis.set_xlabel("Labeled error events")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#BBCBD3")
    axis.tick_params(axis="y", length=0, pad=9)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#E7EEF2", linewidth=0.8)
    axis.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), frameon=False, ncol=4)
    fig.text(
        0.025,
        0.035,
        "The archived Transformer runs scored fewer gold spans because of truncation.",
        ha="left",
        fontsize=8,
        color="#465963",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
