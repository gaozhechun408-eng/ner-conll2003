from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

from ner.labels import bio_to_spans, entity_text
from ner.token_alignment import restore_word_labels


def tokenize_text(text: str) -> list[str]:
    return re.findall(r"\w+(?:[-']\w+)*|[^\w\s]", text, flags=re.UNICODE)


def predict_word_tags(
    model: Any, tokenizer: Any, words: list[str], device: torch.device, max_length: int = 512
) -> list[int]:
    encoded = tokenizer(
        words, is_split_into_words=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    word_ids = encoded.word_ids()
    model_inputs = {
        key: value.to(device)
        for key, value in encoded.items()
        if key in {"input_ids", "attention_mask", "token_type_ids"}
    }
    outputs = model(**model_inputs)
    token_predictions = outputs.logits.argmax(dim=-1)[0].tolist()
    labels = restore_word_labels(word_ids, token_predictions, num_words=len(words))
    if any(label == -100 for label in labels):
        raise ValueError("Input exceeds the model maximum length.")
    return labels


def extract_entities(words: list[str], label_ids: list[int]) -> list[dict[str, Any]]:
    return [
        {
            "type": entity_type,
            "start": start,
            "end": end,
            "text": entity_text(words, (entity_type, start, end)),
        }
        for entity_type, start, end in bio_to_spans(label_ids)
    ]


def load_model_and_tokenizer(model_dir: Path, device: torch.device):
    config = AutoConfig.from_pretrained(model_dir)
    tokenizer_kwargs = {}
    if config.model_type == "roberta":
        tokenizer_kwargs["add_prefix_space"] = True
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **tokenizer_kwargs)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device)
    model.eval()
    return model, tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract named entities from text.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/transformers/roberta_base_seed42/final_model"),
    )
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, tokenizer = load_model_and_tokenizer(args.model_dir, device)
    text = input("Text: ") if args.text is None else args.text
    words = tokenize_text(text)
    labels = predict_word_tags(model, tokenizer, words, device)
    entities = extract_entities(words, labels)
    print({"tokens": words, "entities": entities})


if __name__ == "__main__":
    main()
