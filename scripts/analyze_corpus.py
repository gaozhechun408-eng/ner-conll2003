from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from ner.labels import bio_to_spans, normalize_tag

plt.switch_backend("Agg")

SPLITS = ("train", "validation", "test")
SPLIT_NAMES = ("Train", "Validation", "Test")
ENTITY_TYPES = ("PER", "ORG", "LOC", "MISC")
SPLIT_COLORS = ("#236785", "#7765A5", "#DD8152")
TYPE_COLORS = ("#24658A", "#A85385", "#197D64", "#BA6329")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile the corpus and project entity surfaces.")
    parser.add_argument("--data-dir", type=Path, help="Directory with one JSONL file per split.")
    parser.add_argument("--cache-dir", default=".cache/huggingface")
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_splits(data_dir: Path | None, cache_dir: str) -> dict[str, Any]:
    if data_dir is None:
        from ner.data import load_conll2003

        return load_conll2003(cache_dir=cache_dir)

    splits = {}
    for split in SPLITS:
        path = data_dir / f"{split}.jsonl"
        with path.open(encoding="utf-8") as source:
            splits[split] = [json.loads(line) for line in source if line.strip()]
    return splits


def collect_profile(splits: dict[str, Any]) -> tuple[dict, dict]:
    train_vocabulary = {token for row in splits["train"] for token in row["tokens"]}
    if not train_vocabulary:
        raise ValueError("The training split has no tokens.")

    profile = {
        "token_oov_definition": "Case-sensitive tokens absent from the training token vocabulary.",
        "unseen_entity_definition": "Gold entity surfaces absent from the casefolded training set.",
        "train_vocabulary_size": len(train_vocabulary),
        "splits": {},
    }
    surfaces_by_split = {}
    train_surfaces: set[str] = set()
    for split in SPLITS:
        surfaces = {entity_type: [] for entity_type in ENTITY_TYPES}
        lengths = []
        oov_count = 0
        outside_count = 0
        span_lengths: Counter[int] = Counter()
        for row_number, row in enumerate(splits[split], start=1):
            tokens = row["tokens"]
            tags = row["ner_tags"]
            if len(tokens) != len(tags) or not tokens:
                raise ValueError(
                    f"Empty sentence or token/tag length mismatch in {split}:{row_number}."
                )
            lengths.append(len(tokens))
            oov_count += sum(token not in train_vocabulary for token in tokens)
            outside_count += sum(normalize_tag(tag) == "O" for tag in tags)
            for entity_type, start, end in bio_to_spans(tags):
                surfaces[entity_type].append(" ".join(tokens[start:end]))
                span_lengths[end - start] += 1

        if not lengths or not span_lengths:
            raise ValueError(f"No sentences or gold entities in {split}.")
        if split == "train":
            train_surfaces = {text.casefold() for texts in surfaces.values() for text in texts}
        entity_counts = {entity_type: len(texts) for entity_type, texts in surfaces.items()}
        unseen_counts = {
            entity_type: sum(text.casefold() not in train_surfaces for text in texts)
            for entity_type, texts in surfaces.items()
        }
        token_count = sum(lengths)
        entity_count = sum(entity_counts.values())
        profile["splits"][split] = {
            "sentences": len(lengths),
            "tokens": token_count,
            "sentence_length_median": float(np.median(lengths)),
            "sentence_length_p95": float(np.percentile(lengths, 95)),
            "sentence_length_max": max(lengths),
            "outside_token_count": outside_count,
            "outside_token_rate": outside_count / token_count,
            "token_oov_count": oov_count,
            "token_oov_rate": oov_count / token_count,
            "entity_count": entity_count,
            "entity_counts": entity_counts,
            "entity_length_counts": dict(sorted(span_lengths.items())),
            "unseen_entity_counts": unseen_counts,
            "unseen_entity_rate": sum(unseen_counts.values()) / entity_count,
            "unseen_entity_rate_by_type": {
                entity_type: unseen_counts[entity_type] / support if support else None
                for entity_type, support in entity_counts.items()
            },
        }
        surfaces_by_split[split] = surfaces

    return profile, surfaces_by_split


def unique_surfaces(texts: list[str]) -> dict[str, str]:
    unique = {}
    for text in texts:
        unique.setdefault(text.casefold(), text)
    return unique


def project_surfaces(surfaces: dict, seed: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Fit an unlabeled projection on train and inspect held-out gold surfaces."""
    train_forms = unique_surfaces([text for texts in surfaces["train"].values() for text in texts])
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 4), max_features=512, lowercase=False
    )
    train_vectors = vectorizer.fit_transform(list(train_forms.values())).toarray()
    projection = PCA(n_components=2, svd_solver="randomized", random_state=seed).fit(train_vectors)

    rng = np.random.default_rng(seed)
    candidates = {}
    for entity_type in ENTITY_TYPES:
        candidates[entity_type] = [
            text
            for form, text in unique_surfaces(surfaces["validation"][entity_type]).items()
            if form not in train_forms
        ]
    sample_size = min(200, *(len(texts) for texts in candidates.values()))
    if sample_size < 2:
        raise ValueError("PCA needs at least two unseen validation forms of each entity type.")

    sample_texts = []
    sample_labels = []
    for entity_type, texts in candidates.items():
        sample_texts.extend(rng.choice(texts, size=sample_size, replace=False))
        sample_labels.extend([entity_type] * sample_size)

    sample_vectors = vectorizer.transform(sample_texts).toarray()
    points = projection.transform(sample_vectors)
    stats = {
        "representation": "Case-sensitive character 2–4 gram TF-IDF, fit on unique train surfaces.",
        "fit_split": "train",
        "train_fit_surfaces": len(train_forms),
        "original_dimensions": sample_vectors.shape[1],
        "projected_dimensions": points.shape[1],
        "explained_variance_ratio": projection.explained_variance_ratio_.tolist(),
        "validation_selection": "Balanced sample of unique validation surfaces unseen in train.",
        "validation_unseen_unique_by_type": {
            entity_type: len(texts) for entity_type, texts in candidates.items()
        },
        "validation_sample_per_type": sample_size,
        "validation_zero_vector_count": int((~sample_vectors.any(axis=1)).sum()),
        "silhouette_original": float(silhouette_score(sample_vectors, sample_labels)),
        "silhouette_projected": float(silhouette_score(points, sample_labels)),
        "seed": seed,
    }
    return stats, points, np.asarray(sample_labels)


def format_axis(axis: Any) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color("#BBCBD3")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E7EEF2", linewidth=0.8)


def plot_profile(profile: dict, path: Path) -> None:
    fig, (composition, novelty) = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    fig.suptitle("CoNLL-2003 corpus diagnostics", x=0.025, ha="left", weight="bold", fontsize=16)
    x = np.arange(len(ENTITY_TYPES))
    width = 0.23
    for index, (split, label, color) in enumerate(
        zip(SPLITS, SPLIT_NAMES, SPLIT_COLORS, strict=True)
    ):
        data = profile["splits"][split]
        shares = [data["entity_counts"][key] / data["entity_count"] for key in ENTITY_TYPES]
        composition.bar(x + (index - 1) * width, shares, width, color=color, label=label)

    composition.set_title("Entity mix by split", loc="left", weight="bold")
    composition.set_xticks(x, ENTITY_TYPES)
    composition.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    composition.set_ylabel("Share of gold entities")
    composition.legend(frameon=False, loc="upper center", ncol=3, fontsize=8)
    _, hi = composition.get_ylim()
    composition.set_ylim(0, hi * 1.17)

    y = np.arange(2)
    for index, split in enumerate(SPLITS[1:]):
        data = profile["splits"][split]
        rates = [data["token_oov_rate"], data["unseen_entity_rate"]]
        bars = novelty.bar(y + (index - 0.5) * 0.34, rates, 0.34, color=SPLIT_COLORS[index + 1])
        novelty.bar_label(bars, labels=[f"{rate:.1%}" for rate in rates], padding=2, fontsize=8)

    novelty.set_title("Lexical novelty vs training", loc="left", weight="bold")
    novelty.set_xticks(y, ("OOV tokens", "Unseen entity surfaces"))
    novelty.set_ylabel("Share within measure")
    novelty.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _, hi = novelty.get_ylim()
    novelty.set_ylim(0, hi * 1.16)
    for axis in (composition, novelty):
        format_axis(axis)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_projection(stats: dict, points: np.ndarray, labels: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(8.8, 6), layout="constrained")
    fig.suptitle(
        "Surface-form PCA on unseen validation entities",
        x=0.025,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    explained = stats["explained_variance_ratio"]
    fig.supxlabel(f"PC1  ·  {explained[0]:.1%} of training variance")
    fig.supylabel(f"PC2  ·  {explained[1]:.1%} of training variance")
    for axis, entity_type, color in zip(axes.flat, ENTITY_TYPES, TYPE_COLORS, strict=True):
        selected = labels == entity_type
        axis.scatter(*points[~selected].T, s=8, color="#B1BFC5", alpha=0.32, edgecolors="none")
        axis.scatter(*points[selected].T, s=13, color=color, alpha=0.7, edgecolors="none")
        axis.set_title(
            f"{entity_type}  ·  {int(selected.sum())} forms",
            loc="left",
            color=color,
            weight="bold",
            fontsize=10,
        )
        format_axis(axis)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def write_json(path: Path, result: dict) -> None:
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    profile, surfaces = collect_profile(load_splits(args.data_dir, args.cache_dir))
    pca_stats, points, labels = project_surfaces(surfaces, args.seed)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.metrics_dir / "data_profile.json", profile)
    write_json(args.metrics_dir / "entity_surface_pca.json", pca_stats)
    plot_profile(profile, args.figures_dir / "data_diagnostics.png")
    plot_projection(pca_stats, points, labels, args.figures_dir / "entity_surface_pca.png")
    print(f"Wrote corpus diagnostics to {args.metrics_dir} and {args.figures_dir}.")


if __name__ == "__main__":
    main()
