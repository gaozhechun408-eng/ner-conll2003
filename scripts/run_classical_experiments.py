from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.multiclass import OneVsRestClassifier
from threadpoolctl import threadpool_limits

from ner.labels import LABEL_NAMES, LABEL_TO_ID, bio_to_spans
from ner.metrics import evaluate_entities

FEATURE_SETS = ("lexical", "lexical_shape_affixes")
INVERSE_PENALTIES = (0.5, 2.0)
MIN_WORD_COUNTS = (2, 5, 10)
SHAPES = (
    "number",
    "alphanumeric",
    "uppercase",
    "titlecase",
    "lowercase",
    "mixedcase",
    "punctuation",
)
SHAPE_IDS = {shape: index for index, shape in enumerate(SHAPES)}


@dataclass(frozen=True)
class Sentence:
    tokens: list[str]
    tags: list[int]
    document_id: str | None


def read_sentences(rows: Iterable[dict[str, Any]]) -> list[Sentence]:
    sentences = []
    for index, row in enumerate(rows):
        tokens = row["tokens"]
        tags = [LABEL_TO_ID[tag] if isinstance(tag, str) else int(tag) for tag in row["ner_tags"]]
        if not tokens or len(tokens) != len(tags):
            raise ValueError(f"Token/label length mismatch or empty sentence at row {index}.")
        if not all(0 <= tag < len(LABEL_NAMES) for tag in tags):
            raise ValueError(f"Unknown CoNLL tag ID at row {index}.")
        document_id = row.get("document_id")
        sentences.append(Sentence(list(tokens), tags, document_id))
    if not sentences:
        raise ValueError("The dataset split is empty.")
    return sentences


def read_jsonl(path: Path) -> list[Sentence]:
    with path.open(encoding="utf-8") as stream:
        return read_sentences(json.loads(line) for line in stream if line.strip())


def token_shape(word: str) -> str:
    if word.isdecimal():
        return "number"
    if any(char.isdecimal() for char in word):
        return "alphanumeric"
    if word.isupper():
        return "uppercase"
    if word.istitle():
        return "titlecase"
    if word.islower():
        return "lowercase"
    if any(char.isalpha() for char in word):
        return "mixedcase"
    return "punctuation"


def sparse_features(
    sentences: Sequence[Sentence], *, with_morphology: bool
) -> Iterable[dict[str, str]]:
    for sentence in sentences:
        words = sentence.tokens
        lowercase = [word.casefold() for word in words]
        shapes = [token_shape(word) for word in words] if with_morphology else []
        for index, word in enumerate(words):
            features = {"word": lowercase[index]}
            if index:
                features["previous"] = lowercase[index - 1]
            else:
                features["sentence_start"] = "yes"
            if index + 1 < len(words):
                features["next"] = lowercase[index + 1]
            else:
                features["sentence_end"] = "yes"

            if with_morphology:
                features.update(
                    {
                        "shape": shapes[index],
                        "prefix2": lowercase[index][:2],
                        "prefix3": lowercase[index][:3],
                        "suffix2": lowercase[index][-2:],
                        "suffix3": lowercase[index][-3:],
                        "length": str(min(len(word), 10)),
                        "hyphen": "yes" if "-" in word else "no",
                    }
                )
                if index:
                    features["previous_shape"] = shapes[index - 1]
                if index + 1 < len(words):
                    features["next_shape"] = shapes[index + 1]

            yield features


def token_labels(sentences: Sequence[Sentence]) -> list[int]:
    return [tag for sentence in sentences for tag in sentence.tags]


def restore_sentences(predictions: np.ndarray, sentences: Sequence[Sentence]) -> list[list[int]]:
    lengths = [len(sentence.tokens) for sentence in sentences]
    if len(predictions) != sum(lengths):
        raise ValueError("Expected one predicted label per original token.")
    return [part.tolist() for part in np.split(predictions, np.cumsum(lengths[:-1]))]


def scores(sentences: Sequence[Sentence], predictions: list[list[int]]) -> dict[str, Any]:
    return evaluate_entities([sentence.tags for sentence in sentences], predictions)


def fit_logistic(
    matrix: Any, tags: list[int], inverse_penalty: float, seed: int
) -> OneVsRestClassifier:
    model = OneVsRestClassifier(
        LogisticRegression(C=inverse_penalty, solver="liblinear", max_iter=200, random_state=seed)
    )
    return model.fit(matrix, tags)


def bio_constraints() -> tuple[np.ndarray, np.ndarray]:
    initial = np.ones(len(LABEL_NAMES), dtype=bool)
    transitions = np.ones((len(LABEL_NAMES), len(LABEL_NAMES)), dtype=bool)
    for next_id, label in enumerate(LABEL_NAMES):
        if label.startswith("I-"):
            initial[next_id] = False
            transitions[:, next_id] = [
                previous in {label, "B-" + label[2:]} for previous in LABEL_NAMES
            ]
    return initial, transitions


def log_probabilities(counts: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(counts / counts.sum(axis=-1, keepdims=True))


class BioHMM:
    """Supervised add-smoothed HMM with learned tag transitions and BIO-constrained decoding."""

    def __init__(self, minimum_word_count: int) -> None:
        self.minimum_word_count = minimum_word_count
        self.vocabulary: dict[str, int] = {}

    def symbol(self, word: str) -> int:
        word_id = self.vocabulary.get(word.casefold())
        return SHAPE_IDS[token_shape(word)] if word_id is None else word_id

    def fit(self, sentences: Sequence[Sentence]) -> None:
        counts = Counter(word.casefold() for sentence in sentences for word in sentence.tokens)
        retained_words = sorted(
            word for word, count in counts.items() if count >= self.minimum_word_count
        )
        self.vocabulary = {word: index + len(SHAPES) for index, word in enumerate(retained_words)}

        start_mask, transition_mask = bio_constraints()
        start_counts = np.full(len(LABEL_NAMES), 0.1)
        transition_counts = np.full((len(LABEL_NAMES), len(LABEL_NAMES)), 0.1)
        emission_counts = np.full((len(LABEL_NAMES), len(SHAPES) + len(self.vocabulary)), 0.1)
        for sentence in sentences:
            start_counts[sentence.tags[0]] += 1
            for previous, following in zip(sentence.tags, sentence.tags[1:]):
                transition_counts[previous, following] += 1
            for word, tag in zip(sentence.tokens, sentence.tags, strict=True):
                emission_counts[tag, self.symbol(word)] += 1

        self.start_log_probs = log_probabilities(start_counts * start_mask)
        self.transition_log_probs = log_probabilities(transition_counts * transition_mask)
        self.emission_log_probs = log_probabilities(emission_counts)

    def predict(self, sentence: Sentence) -> list[int]:
        symbols = [self.symbol(word) for word in sentence.tokens]
        running = self.start_log_probs + self.emission_log_probs[:, symbols[0]]
        backpointers = []
        tag_ids = np.arange(len(LABEL_NAMES))
        for symbol in symbols[1:]:
            incoming = running[:, None] + self.transition_log_probs
            previous_ids = incoming.argmax(axis=0)
            backpointers.append(previous_ids)
            running = incoming[previous_ids, tag_ids] + self.emission_log_probs[:, symbol]

        best = int(running.argmax())
        sequence = [best]
        for previous_ids in reversed(backpointers):
            best = int(previous_ids[best])
            sequence.append(best)
        return sequence[::-1]


def metadata(sentences: Sequence[Sentence]) -> dict[str, int]:
    return {"sentences": len(sentences), "tokens": sum(len(item.tokens) for item in sentences)}


def folds_for(
    sentences: Sequence[Sentence], fold_count: int, seed: int
) -> tuple[str, Iterable[tuple[np.ndarray, np.ndarray]]]:
    indexes = np.arange(len(sentences))
    document_ids = [sentence.document_id for sentence in sentences]
    if any(document_id is not None for document_id in document_ids):
        if any(document_id is None for document_id in document_ids):
            raise ValueError("Supply document_id for every training sentence or for none.")
        return "document_group_kfold", GroupKFold(fold_count).split(indexes, groups=document_ids)
    return "shuffled_sentence_kfold", KFold(fold_count, shuffle=True, random_state=seed).split(
        indexes
    )


def cv_summary(values: list[float]) -> dict[str, Any]:
    return {"fold_f1": values, "mean_f1": mean(values), "sample_stdev_f1": stdev(values)}


def select_settings(
    train: list[Sentence], fold_count: int, seed: int
) -> tuple[dict[str, Any], int, float]:
    strategy, folds = folds_for(train, fold_count, seed)
    groups = []
    hmm_runs: dict[int, list[float]] = {threshold: [] for threshold in MIN_WORD_COUNTS}
    logistic_runs: dict[tuple[str, float], list[float]] = {
        (features, penalty): [] for features in FEATURE_SETS for penalty in INVERSE_PENALTIES
    }
    for fold_index, (train_indexes, held_indexes) in enumerate(folds, start=1):
        fold_train = [train[index] for index in train_indexes]
        held_out = [train[index] for index in held_indexes]
        train_documents = {sentence.document_id for sentence in fold_train} - {None}
        held_documents = {sentence.document_id for sentence in held_out} - {None}
        if train_documents & held_documents:
            raise ValueError(f"Document leakage in fold {fold_index}.")
        groups.append(
            {
                "fold": fold_index,
                "training": {**metadata(fold_train), "documents": len(train_documents)},
                "held_out": {**metadata(held_out), "documents": len(held_documents)},
            }
        )
        for threshold in MIN_WORD_COUNTS:
            hmm = BioHMM(threshold)
            hmm.fit(fold_train)
            predictions = [hmm.predict(sentence) for sentence in held_out]
            hmm_runs[threshold].append(scores(held_out, predictions)["micro"]["f1"])

        tags = token_labels(fold_train)
        for feature_set in FEATURE_SETS:
            with_morphology = feature_set == "lexical_shape_affixes"
            encoder = DictVectorizer(sort=False)
            train_matrix = encoder.fit_transform(
                sparse_features(fold_train, with_morphology=with_morphology)
            )
            held_matrix = encoder.transform(
                sparse_features(held_out, with_morphology=with_morphology)
            )
            for penalty in INVERSE_PENALTIES:
                model = fit_logistic(train_matrix, tags, penalty, seed)
                predictions = restore_sentences(model.predict(held_matrix), held_out)
                logistic_runs[feature_set, penalty].append(
                    scores(held_out, predictions)["micro"]["f1"]
                )
        print(f"Completed training-only CV fold {fold_index}/{fold_count}", flush=True)

    best_threshold = max(MIN_WORD_COUNTS, key=lambda threshold: mean(hmm_runs[threshold]))
    best_penalty = max(
        INVERSE_PENALTIES,
        key=lambda penalty: mean(
            mean(logistic_runs[feature_set, penalty]) for feature_set in FEATURE_SETS
        ),
    )
    details = {
        "training_partition": "official_train",
        "strategy": strategy,
        "folds": groups,
        "metric": "strict_entity_micro_f1",
        "hmm_selection_rule": "highest_mean_fold_f1",
        "logistic_selection_rule": "highest_mean_fold_f1_averaged_across_both_feature_sets",
        "hmm_candidates": [
            {"minimum_word_count": threshold, **cv_summary(values)}
            for threshold, values in hmm_runs.items()
        ],
        "logistic_candidates": [
            {"feature_set": features, "C": penalty, **cv_summary(values)}
            for (features, penalty), values in logistic_runs.items()
        ],
        "selected_hmm_minimum_word_count": best_threshold,
        "selected_logistic_C": best_penalty,
    }
    return details, best_threshold, best_penalty


def train_surfaces(sentences: Sequence[Sentence]) -> set[tuple[str, ...]]:
    surfaces = set()
    for sentence in sentences:
        lowercase = [word.casefold() for word in sentence.tokens]
        surfaces.update(
            tuple(lowercase[start:end]) for _, start, end in bio_to_spans(sentence.tags)
        )
    return surfaces


def surface_recall(
    sentences: Sequence[Sentence],
    predictions: list[list[int]],
    seen_surfaces: set[tuple[str, ...]],
) -> dict[str, dict[str, int | float]]:
    support: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for sentence, predicted in zip(sentences, predictions, strict=True):
        lowercase = [word.casefold() for word in sentence.tokens]
        predicted_spans = set(bio_to_spans(predicted))
        for span in bio_to_spans(sentence.tags):
            _, start, end = span
            bucket = "seen" if tuple(lowercase[start:end]) in seen_surfaces else "unseen"
            support[bucket] += 1
            correct[bucket] += int(span in predicted_spans)
    return {
        bucket: {
            "support": support[bucket],
            "correct": correct[bucket],
            "recall": correct[bucket] / support[bucket] if support[bucket] else 0.0,
        }
        for bucket in ("seen", "unseen")
    }


def final_scores(
    train: list[Sentence],
    evaluation_splits: dict[str, list[Sentence]],
    threshold: int,
    penalty: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    seen_surfaces = train_surfaces(train)
    novelty = {}
    hmm = BioHMM(threshold)
    hmm.fit(train)
    hmm_scores = {}
    for split, sentences in evaluation_splits.items():
        predictions = [hmm.predict(sentence) for sentence in sentences]
        hmm_scores[split] = scores(sentences, predictions)
        if split == "test":
            novelty["hmm"] = surface_recall(sentences, predictions, seen_surfaces)
    result = {"hmm": hmm_scores}
    for feature_set in FEATURE_SETS:
        with_morphology = feature_set == "lexical_shape_affixes"
        model_name = f"logistic_{feature_set}"
        encoder = DictVectorizer(sort=False)
        train_matrix = encoder.fit_transform(
            sparse_features(train, with_morphology=with_morphology)
        )
        model = fit_logistic(train_matrix, token_labels(train), penalty, seed)
        logistic_scores = {}
        for split, sentences in evaluation_splits.items():
            matrix = encoder.transform(sparse_features(sentences, with_morphology=with_morphology))
            predictions = restore_sentences(model.predict(matrix), sentences)
            logistic_scores[split] = scores(sentences, predictions)
            if split == "test":
                novelty[model_name] = surface_recall(sentences, predictions, seen_surfaces)
        result[model_name] = logistic_scores
    return result, novelty


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and compare classical CoNLL NER baselines.")
    parser.add_argument("--data-dir", type=Path, help="Directory with official split JSONL files.")
    parser.add_argument("--cache-dir", default=".cache/huggingface")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("results/metrics/classical_experiments.json")
    )
    args = parser.parse_args()

    if args.data_dir is None:
        from ner.data import DATASET_NAME, load_conll2003

        dataset = load_conll2003(cache_dir=args.cache_dir)
        train = read_sentences(dataset["train"])
        data_source = DATASET_NAME
    else:
        train = read_jsonl(args.data_dir / "train.jsonl")
        data_source = "CoNLL-2003 split JSONL"

    # One CPU thread gives predictable runtime for the small dense operations in this experiment.
    with threadpool_limits(limits=1):
        cv, threshold, penalty = select_settings(train, args.folds, args.seed)
        split_names = ("validation", "test")
        if args.data_dir is None:
            evaluation_splits = {split: read_sentences(dataset[split]) for split in split_names}
        else:
            evaluation_splits = {
                split: read_jsonl(args.data_dir / f"{split}.jsonl") for split in split_names
            }
        result, novelty = final_scores(train, evaluation_splits, threshold, penalty, args.seed)

    payload = {
        "dataset": data_source,
        "seed": args.seed,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "splits": {
            name: metadata(rows) for name, rows in {"train": train, **evaluation_splits}.items()
        },
        "cross_validation": cv,
        "fit_partition": "official_train",
        "evaluation": result,
        "test_surface_novelty": novelty,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for model, split_results in result.items():
        print(f"{model} test micro F1 = {split_results['test']['micro']['f1']:.4f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
