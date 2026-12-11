#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from traffic_detection.data.dataset import MemmapPacketDataset
from traffic_detection.data.splits import load_holdout_split
from traffic_detection.models import build_model, preset
from traffic_detection.training.loop import evaluate, train_one_epoch
from traffic_detection.training.losses import CrossEntropyObjective, make_class_weights
from traffic_detection.training.schedules import OneCycleSchedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the packet-sequence CNN")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/cnn"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weight-alpha", type=float, default=0.25)
    parser.add_argument("--max-class-weight", type=float, default=5.0)
    parser.add_argument("--val-size", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument(
        "--split-dir",
        type=Path,
        help="train/validation/test split from scripts/efficiency/make_split.py; "
        "test rows are then never read here (replaces --val-size and --seed for the split)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x_path = args.data_dir / "train_packets.npy"
    y_path = args.data_dir / "train_labels.npy"
    labels_path = args.data_dir / "classes.json"
    y = np.load(y_path, mmap_mode="r")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    n_classes = len(labels)

    all_indices = np.arange(len(y), dtype=np.int32)
    if args.max_train_rows and args.max_train_rows < len(all_indices):
        selected, _ = train_test_split(
            all_indices,
            train_size=args.max_train_rows,
            random_state=args.seed,
            stratify=np.asarray(y),
        )
        all_indices = selected.astype(np.int32, copy=False)
    if args.split_dir is not None:
        if args.max_train_rows:
            raise ValueError("--max-train-rows cannot be combined with --split-dir")
        split = load_holdout_split(args.split_dir)
        train_idx, val_idx = split.train, split.validation
        print(f"split {split.fingerprint}: train={len(train_idx):,}, validation={len(val_idx):,}, "
              f"test={len(split.test):,} (not used)")
    else:
        train_idx, val_idx = train_test_split(
            all_indices,
            test_size=args.val_size,
            random_state=args.seed,
            stratify=np.asarray(y)[all_indices],
        )
    train_idx = train_idx.astype(np.int32, copy=False)
    val_idx = val_idx.astype(np.int32, copy=False)
    np.save(args.output_dir / "val_indices.npy", val_idx)

    train_dataset = MemmapPacketDataset(x_path, y_path, train_idx)
    val_dataset = MemmapPacketDataset(x_path, y_path, val_idx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    class_weights = make_class_weights(
        np.asarray(y)[train_idx],
        n_classes,
        alpha=args.class_weight_alpha,
        max_weight=args.max_class_weight,
    )

    model = build_model(preset("baseline_cnn", n_classes)).to(device)
    objective = CrossEntropyObjective(
        torch.as_tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.02,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    schedule = OneCycleSchedule(
        optimizer,
        max_lr=args.learning_rate,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_macro_f1 = -1.0
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            objective=objective,
            optimizer=optimizer,
            schedule=schedule,
            scaler=scaler,
            device=device,
            description=f"epoch {epoch}/{args.epochs}",
        )
        metrics = evaluate(model, val_loader, device, n_classes)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            **metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        (args.output_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if row["macro_f1"] > best_macro_f1:
            best_macro_f1 = row["macro_f1"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "num_classes": n_classes,
                    "labels": labels,
                    "epoch": epoch,
                    "metrics": row,
                },
                args.output_dir / "best.pt",
            )


if __name__ == "__main__":
    main()
