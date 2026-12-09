#!/usr/bin/env python3
"""Train one deployment candidate on the common efficiency split."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from traffic_detection.cross_validation import balanced_sample_indices
from traffic_detection.dataset import MemmapPacketDataset
from traffic_detection.experiment_models import (
    build_model,
    default_model_config,
    parameter_bytes,
    parameter_count,
)
from traffic_detection.metrics import confusion_matrix, f1_from_confusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=["baseline_cnn", "tiny_cnn", "micro_cnn", "depthwise_cnn", "mlp"],
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weight-alpha", type=float, default=0.25)
    parser.add_argument("--max-class-weight", type=float, default=5.0)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--early-stopping", type=int, default=3)
    parser.add_argument("--cap-per-class", type=int, default=0)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--classifier-dim", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--size-embedding-dim", type=int)
    parser.add_argument("--evaluate-test", action="store_true")
    return parser.parse_args()


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_classes: int,
) -> dict[str, float]:
    model.eval()
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    with torch.inference_mode():
        for packets, target in tqdm(loader, desc="evaluation", leave=False):
            prediction = model(packets.to(device, non_blocking=True)).argmax(dim=1)
            matrix += confusion_matrix(target.numpy(), prediction.cpu().numpy(), n_classes)
    metrics = f1_from_confusion(matrix)
    return {
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "accuracy": float(metrics["accuracy"]),
    }


def make_loader(
    data_dir: Path,
    indices: np.ndarray,
    *,
    batch_size: int,
    workers: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    dataset = MemmapPacketDataset(
        data_dir / "train_packets.npy",
        data_dir / "train_labels.npy",
        indices,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.early_stopping < 1:
        raise ValueError("epochs and early-stopping must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    labels = np.load(args.data_dir / "train_labels.npy", mmap_mode="r")
    classes = json.loads((args.data_dir / "classes.json").read_text(encoding="utf-8"))
    n_classes = len(classes)
    train_indices = np.load(args.split_dir / "train_indices.npy")
    validation_indices = np.load(args.split_dir / "validation_indices.npy")
    if args.cap_per_class > 0:
        local = balanced_sample_indices(
            np.asarray(labels)[train_indices], args.cap_per_class, args.seed
        )
        train_indices = train_indices[local]

    config = default_model_config(args.model, n_classes)
    overrides = {
        "hidden_dim": args.hidden_dim,
        "classifier_dim": args.classifier_dim,
        "dropout": args.dropout,
        "size_embedding_dim": args.size_embedding_dim,
    }
    config = replace(
        config, **{key: value for key, value in overrides.items() if value is not None}
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    train_loader = make_loader(
        args.data_dir,
        train_indices,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=True,
        device=device,
    )
    validation_loader = make_loader(
        args.data_dir,
        validation_indices,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=False,
        device=device,
    )

    counts = np.bincount(
        np.asarray(labels)[train_indices], minlength=n_classes
    ).astype(np.float64)
    class_weights = (counts.max() / np.maximum(counts, 1.0)) ** args.class_weight_alpha
    class_weights = np.minimum(class_weights, args.max_class_weight)
    class_weights /= class_weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.learning_rate,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    experiment = {
        "model": args.model,
        "model_config": config.to_dict(),
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "class_weight_alpha": args.class_weight_alpha,
            "max_class_weight": args.max_class_weight,
            "label_smoothing": args.label_smoothing,
            "early_stopping": args.early_stopping,
            "cap_per_class": args.cap_per_class,
            "seed": args.seed,
        },
        "device": str(device),
        "train_rows": int(len(train_indices)),
        "validation_rows": int(len(validation_indices)),
        "parameter_count": parameter_count(model),
        "parameter_bytes": parameter_bytes(model),
        "history": [],
    }
    print(json.dumps({key: value for key, value in experiment.items() if key != "history"}, indent=2))

    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        progress = tqdm(train_loader, desc=f"{args.model} epoch {epoch}/{args.epochs}")
        for packets, target in progress:
            packets = packets.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(packets)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(packets)
            seen += len(packets)
            progress.set_postfix(loss=f"{loss_sum / max(seen, 1):.4f}")

        validation_metrics = evaluate(model, validation_loader, device, n_classes)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(seen, 1),
            **validation_metrics,
        }
        experiment["history"].append(row)
        print(json.dumps(row, ensure_ascii=False))
        if row["macro_f1"] > best_f1:
            best_f1 = row["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": config.to_dict(),
                    "num_classes": n_classes,
                    "labels": classes,
                    "epoch": epoch,
                    "metrics": row,
                },
                args.output_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1
        experiment["best_epoch"] = best_epoch
        experiment["best_validation"] = max(
            experiment["history"], key=lambda item: item["macro_f1"]
        )
        (args.output_dir / "experiment.json").write_text(
            json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if epochs_without_improvement >= args.early_stopping:
            print(f"Early stopping after {epoch} epochs")
            break

    experiment["training_seconds"] = time.perf_counter() - started
    experiment["best_epoch"] = best_epoch
    experiment["best_validation"] = max(
        experiment["history"], key=lambda item: item["macro_f1"]
    )
    experiment["checkpoint_bytes"] = (args.output_dir / "best.pt").stat().st_size

    if args.evaluate_test:
        checkpoint = torch.load(
            args.output_dir / "best.pt", map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state"])
        test_indices = np.load(args.split_dir / "test_indices.npy")
        test_loader = make_loader(
            args.data_dir,
            test_indices,
            batch_size=args.batch_size,
            workers=args.workers,
            shuffle=False,
            device=device,
        )
        experiment["test"] = evaluate(model, test_loader, device, n_classes)
        del test_loader

    (args.output_dir / "experiment.json").write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(experiment, ensure_ascii=False, indent=2))
    del model, train_loader, validation_loader
    gc.collect()


if __name__ == "__main__":
    main()
