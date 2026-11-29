from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from ner.data import load_conll2003
from ner.labels import ID_TO_LABEL, LABEL_TO_ID, bio_to_spans
from ner.token_alignment import load_tokenizer, tokenize_and_align_labels
from ner.transformer_eval import compute_transformer_metrics, valid_sequences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a Transformer for NER.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--evaluate-checkpoint",
        type=Path,
        help="Evaluate a saved model and tokenizer on full test sentences without training.",
    )
    args = parser.parse_args()
    if args.evaluate_checkpoint and args.debug:
        parser.error("--evaluate-checkpoint cannot be combined with --debug")
    if args.evaluate_checkpoint and not args.evaluate_checkpoint.is_dir():
        parser.error("--evaluate-checkpoint must point to a saved model and tokenizer directory")
    return args


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("Config file must contain a YAML mapping.")
    return config


def tokenize_split(dataset: Any, tokenizer: Any, max_length: int) -> Any:
    return dataset.map(
        lambda examples: tokenize_and_align_labels(
            examples, tokenizer=tokenizer, max_length=max_length, require_complete=True
        ),
        batched=True,
        remove_columns=dataset.column_names,
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config["seed"])
    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]
    path_config = config["paths"]

    dataset = load_conll2003(cache_dir=data_config.get("cache_dir"))
    model_name = model_config["name"]
    if args.debug:
        dataset["train"] = dataset["train"].select(range(min(256, len(dataset["train"]))))
        dataset["validation"] = dataset["validation"].select(
            range(min(128, len(dataset["validation"])))
        )
        dataset["test"] = dataset["test"].select(range(min(128, len(dataset["test"]))))
        model_name = model_config["debug_name"]
        training_config["num_train_epochs"] = 1

    training_run = args.evaluate_checkpoint is None
    model_source = str(args.evaluate_checkpoint) if args.evaluate_checkpoint else model_name
    tokenizer = load_tokenizer(model_source, base_model=model_name)
    max_length = int(data_config["max_length"])
    if not 1 <= max_length <= tokenizer.model_max_length:
        raise ValueError(f"data.max_length must be between 1 and {tokenizer.model_max_length}.")
    tokenized_train = (
        tokenize_split(dataset["train"], tokenizer, max_length) if training_run else None
    )
    tokenized_validation = (
        tokenize_split(dataset["validation"], tokenizer, max_length) if training_run else None
    )
    tokenized_test = tokenize_split(dataset["test"], tokenizer, max_length)

    set_seed(seed)
    if training_run:
        model = AutoModelForTokenClassification.from_pretrained(
            model_source,
            num_labels=len(ID_TO_LABEL),
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
        )
    else:
        model = AutoModelForTokenClassification.from_pretrained(model_source)
        if model.config.id2label != ID_TO_LABEL:
            raise ValueError("Saved checkpoint labels do not match the CoNLL-2003 label order.")
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    run_name = args.run_name or f"{config['name']}_seed{seed}"
    if not training_run:
        run_name = f"{run_name}_full_eval"
    if args.debug:
        run_name = f"{run_name}_debug"
        output_dir = Path("artifacts/debug") / run_name
        metrics_dir = output_dir
    else:
        output_dir = Path(path_config["output_dir"]) / run_name
        metrics_dir = Path(path_config["metrics_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=run_name,
        overwrite_output_dir=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        logging_dir=str(output_dir / "logs"),
        learning_rate=float(training_config["learning_rate"]),
        per_device_train_batch_size=int(training_config["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(training_config["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(training_config["gradient_accumulation_steps"]),
        weight_decay=float(training_config["weight_decay"]),
        warmup_ratio=float(training_config["warmup_ratio"]),
        num_train_epochs=float(training_config["num_train_epochs"]),
        max_grad_norm=float(training_config["max_grad_norm"]),
        fp16=torch.cuda.is_available() and bool(training_config["fp16"]),
        save_total_limit=2,
        load_best_model_at_end=training_run,
        metric_for_best_model="f1",
        greater_is_better=True,
        dataloader_num_workers=int(training_config.get("num_workers", 0)),
        report_to="none",
        seed=seed,
        data_seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=data_collator,
        compute_metrics=compute_transformer_metrics,
        callbacks=(
            [EarlyStoppingCallback(int(training_config["early_stopping_patience"]))]
            if training_run
            else []
        ),
    )

    if training_run:
        trainer.train()
        final_model_dir = output_dir / "final_model"
        trainer.save_model(final_model_dir)
        tokenizer.save_pretrained(final_model_dir)

    predictions = trainer.predict(tokenized_test, metric_key_prefix="test")
    predicted_ids = np.argmax(predictions.predictions, axis=-1)
    gold_sequences, _ = valid_sequences(predicted_ids, predictions.label_ids)
    if gold_sequences != list(dataset["test"]["ner_tags"]):
        raise ValueError("Scored labels did not match the full test split.")
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        predictions=predicted_ids,
        labels=predictions.label_ids,
    )

    output = {
        "run_name": run_name,
        "model": "transformer",
        "base_model": model_name,
        "seed": seed,
        "checkpoint_source": str(args.evaluate_checkpoint) if args.evaluate_checkpoint else None,
        "best_metric": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "test_metrics": predictions.metrics,
        "test_coverage": {
            "sentences": len(gold_sequences),
            "words": sum(map(len, gold_sequences)),
            "gold_entities": sum(len(bio_to_spans(tags)) for tags in gold_sequences),
        },
        "log_history": trainer.state.log_history,
        "config": config,
    }
    metrics_path = metrics_dir / f"{run_name}.json"
    metrics_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))

    del trainer
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
