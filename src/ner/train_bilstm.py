from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ner.baseline_data import NERDataset, Vocabulary, collate_batch
from ner.data import load_conll2003
from ner.labels import ID_TO_LABEL
from ner.metrics import compute_metrics
from ner.models.bilstm_crf import BiLSTMCRF


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BiLSTM-CRF NER model.")
    parser.add_argument("--config", type=Path, default=Path("configs/bilstm_crf.yaml"))
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--no-pretrained-embeddings",
        action="store_true",
        help="Use randomly initialized embeddings and keep other model settings unchanged.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("Config file must contain a YAML mapping.")
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: BiLSTMCRF,
    dataloader: DataLoader,
    optimizer: AdamW,
    device: torch.device,
    grad_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        tags = batch["tags"].to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(input_ids, attention_mask, tags)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = input_ids.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def evaluate(
    model: BiLSTMCRF,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    gold_sequences: list[list[int]] = []
    pred_sequences: list[list[int]] = []
    records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            predictions = model.decode(input_ids, attention_mask)
            gold_tags = batch["tags"].tolist()

            for idx, (tokens, sentence_predictions) in enumerate(
                zip(batch["tokens"], predictions, strict=True)
            ):
                length = int(attention_mask[idx].sum().item())
                gold = gold_tags[idx][:length]
                predicted = sentence_predictions
                if len(tokens) != length or len(predicted) != length:
                    raise ValueError("Scored labels did not cover every word in a sentence.")
                gold_sequences.append(gold)
                pred_sequences.append(predicted)
                records.append(
                    {
                        "sentence_index": batch["sentence_indices"][idx],
                        "tokens": tokens,
                        "gold_tags": [ID_TO_LABEL[tag] for tag in gold],
                        "pred_tags": [ID_TO_LABEL[tag] for tag in predicted],
                    }
                )

    return compute_metrics(gold_sequences, pred_sequences), records


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config["seed"])
    set_seed(seed)

    data_config = config["data"]
    train_config = config["training"]
    model_config = config["model"]
    path_config = config["paths"]

    dataset = load_conll2003(cache_dir=data_config.get("cache_dir"))
    vocabulary = Vocabulary.build(dataset["train"]["tokens"])
    if args.debug:
        dataset["train"] = dataset["train"].select(range(min(256, len(dataset["train"]))))
        dataset["validation"] = dataset["validation"].select(
            range(min(128, len(dataset["validation"])))
        )
        dataset["test"] = dataset["test"].select(range(min(128, len(dataset["test"]))))
        train_config["max_epochs"] = 1
        model_config["embedding_dim"] = 50
        model_config["hidden_dim"] = 32
        train_config["batch_size"] = 8

    pretrained_embeddings = None
    if args.debug or args.no_pretrained_embeddings:
        model_config["pretrained_embeddings"] = None
    embeddings_path = model_config.get("pretrained_embeddings")
    if embeddings_path:
        payload = torch.load(Path(embeddings_path), map_location="cpu", weights_only=True)
        if payload["vocabulary"] != vocabulary.to_dict():
            raise ValueError("Embedding vocabulary does not match training vocabulary.")
        pretrained_embeddings = payload["vectors"]
        model_config["embedding_dim"] = int(payload["vectors"].shape[1])
    train_dataset = NERDataset(
        dataset["train"], vocabulary, max_length=data_config.get("max_length")
    )
    validation_dataset = NERDataset(dataset["validation"], vocabulary)
    test_dataset = NERDataset(dataset["test"], vocabulary)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(seed)
    num_workers = int(train_config.get("num_workers", 0))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        generator=generator,
        collate_fn=collate_batch,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = BiLSTMCRF(
        vocab_size=len(vocabulary),
        num_tags=len(ID_TO_LABEL),
        embedding_dim=int(model_config["embedding_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        pretrained_embeddings=pretrained_embeddings,
        freeze_embeddings=bool(model_config.get("freeze_embeddings", False)),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )

    default_name = "bilstm_crf_random" if args.no_pretrained_embeddings else "bilstm_crf"
    run_name = args.run_name or f"{default_name}_seed{seed}"
    if args.debug:
        run_name = f"{run_name}_debug"
        checkpoint_dir = Path("artifacts/debug") / run_name
        metrics_dir = checkpoint_dir
        predictions_dir = checkpoint_dir
    else:
        checkpoint_dir = Path(path_config["checkpoint_dir"]) / run_name
        metrics_dir = Path(path_config["metrics_dir"])
        predictions_dir = Path(path_config["predictions_dir"])

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "best.pt"

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    patience = int(train_config["patience"])

    for epoch in range(1, int(train_config["max_epochs"]) + 1):
        start_time = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, float(train_config["grad_clip"])
        )
        validation_metrics, _ = evaluate(model, validation_loader, device)
        elapsed = time.perf_counter() - start_time
        val_f1 = float(validation_metrics["micro"]["f1"])
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_f1": val_f1, "seconds": elapsed}
        )
        print(f"epoch={epoch} loss={train_loss:.4f} val_f1={val_f1:.4f} seconds={elapsed:.1f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": {
                        key: value.detach().cpu() for key, value in model.state_dict().items()
                    },
                    "vocabulary": vocabulary.to_dict(),
                    "config": config,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_f1": best_val_f1,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, predictions = evaluate(model, test_loader, device)

    prediction_path = predictions_dir / f"{run_name}_test.jsonl"
    with prediction_path.open("w", encoding="utf-8") as stream:
        for record in predictions:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    output = {
        "run_name": run_name,
        "model": "bilstm_crf",
        "seed": seed,
        "device": str(device),
        "vocab_size": len(vocabulary),
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "history": history,
        "test_metrics": test_metrics,
        "test_coverage": {
            "sentences": len(predictions),
            "words": sum(len(record["tokens"]) for record in predictions),
            "gold_entities": int(test_metrics["micro"]["support"]),
        },
        "config": config,
    }
    metrics_path = metrics_dir / f"{run_name}.json"
    metrics_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
