#!/usr/bin/env python3
"""Evaluate one checkpoint and describe where its errors occur."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from traffic_detection.dataset import MemmapPacketDataset
from traffic_detection.experiment_models import build_model, config_from_checkpoint
from traffic_detection.metrics import confusion_matrix, f1_from_confusion


LENGTH_BINS = np.asarray([0, 5, 10, 15, 20, 25, 30], dtype=np.int16)
BYTE_BINS = np.asarray([0, 1_000, 5_000, 10_000, 20_000, np.iinfo(np.int32).max])
CHANGE_BINS = np.asarray([-1, 0, 2, 5, 10, 29], dtype=np.int16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-rows", type=int, default=0)
    return parser.parse_args()


def bin_label(edges: np.ndarray, index: int) -> str:
    low = int(edges[index] + 1)
    high = int(edges[index + 1])
    if high == np.iinfo(np.int32).max:
        return f">={low}"
    return f"{low}-{high}"


def sliced_rows(
    name: str,
    values: np.ndarray,
    edges: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    n_classes: int,
) -> list[dict[str, object]]:
    bucket = np.digitize(values, edges[1:-1], right=True)
    rows: list[dict[str, object]] = []
    for index in range(len(edges) - 1):
        selected = bucket == index
        if not np.any(selected):
            continue
        metrics = f1_from_confusion(
            confusion_matrix(target[selected], prediction[selected], n_classes)
        )
        present = metrics["support"] > 0
        rows.append(
            {
                "slice": name,
                "group": bin_label(edges, index),
                "rows": int(selected.sum()),
                "classes_present": int(present.sum()),
                "macro_f1": float(metrics["per_class_f1"][present].mean()),
                "macro_f1_all_classes": float(metrics["macro_f1"]),
                "weighted_f1": float(metrics["weighted_f1"]),
                "accuracy": float(metrics["accuracy"]),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(device_name)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(checkpoint)
    classes = [str(value) for value in checkpoint["labels"]]
    n_classes = len(classes)
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    indices = np.load(args.split_dir / "test_indices.npy")
    if args.max_rows > 0 and args.max_rows < len(indices):
        labels = np.load(args.data_dir / "train_labels.npy", mmap_mode="r")
        from sklearn.model_selection import train_test_split

        indices, _ = train_test_split(
            indices,
            train_size=args.max_rows,
            random_state=42,
            stratify=np.asarray(labels)[indices],
        )
    dataset = MemmapPacketDataset(
        args.data_dir / "train_packets.npy",
        args.data_dir / "train_labels.npy",
        indices,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    target_parts: list[np.ndarray] = []
    prediction_parts: list[np.ndarray] = []
    confidence_parts: list[np.ndarray] = []
    margin_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for packets, target in tqdm(loader, desc=f"error analysis: {config.name}"):
            probability = torch.softmax(model(packets.to(device, non_blocking=True)), dim=1)
            top = probability.topk(k=2, dim=1)
            target_parts.append(target.numpy().astype(np.int16, copy=False))
            prediction_parts.append(top.indices[:, 0].cpu().numpy().astype(np.int16))
            confidence_parts.append(top.values[:, 0].cpu().numpy().astype(np.float32))
            margin_parts.append((top.values[:, 0] - top.values[:, 1]).cpu().numpy().astype(np.float32))

    target = np.concatenate(target_parts)
    prediction = np.concatenate(prediction_parts)
    confidence = np.concatenate(confidence_parts)
    margin = np.concatenate(margin_parts)
    packets = np.load(args.data_dir / "train_packets.npy", mmap_mode="r")[indices]
    packets_i32 = np.asarray(packets, dtype=np.int32)
    valid = packets_i32 != 0
    length = valid.sum(axis=1)
    total_bytes = np.abs(packets_i32).sum(axis=1)
    direction_changes = (
        valid[:, :-1]
        & valid[:, 1:]
        & (np.sign(packets_i32[:, :-1]) != np.sign(packets_i32[:, 1:]))
    ).sum(axis=1)

    matrix = confusion_matrix(target, prediction, n_classes)
    metrics = f1_from_confusion(matrix)
    correct = prediction == target
    summary = {
        "model": config.name,
        "rows": int(len(target)),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "accuracy": float(metrics["accuracy"]),
        "mean_confidence_correct": float(confidence[correct].mean()),
        "mean_confidence_incorrect": float(confidence[~correct].mean()),
        "mean_margin_correct": float(margin[correct].mean()),
        "mean_margin_incorrect": float(margin[~correct].mean()),
    }
    per_class = pd.DataFrame(
        {
            "class_index": np.arange(n_classes),
            "app_service": classes,
            "support": metrics["support"].astype(np.int64),
            "f1": metrics["per_class_f1"],
        }
    ).sort_values("f1")
    per_class.to_csv(args.output_dir / "per_class_metrics.csv", index=False)

    slices = []
    slices.extend(sliced_rows("flow_length", length, LENGTH_BINS, target, prediction, n_classes))
    slices.extend(sliced_rows("total_abs_bytes", total_bytes, BYTE_BINS, target, prediction, n_classes))
    slices.extend(
        sliced_rows(
            "direction_changes", direction_changes, CHANGE_BINS, target, prediction, n_classes
        )
    )
    slice_frame = pd.DataFrame(slices)
    slice_frame.to_csv(args.output_dir / "error_slices.csv", index=False)

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for axis, (slice_name, group) in zip(axes, slice_frame.groupby("slice", sort=False)):
        axis.plot(group["group"], group["macro_f1"], marker="o", color="#0F766E")
        axis.set_title(slice_name.replace("_", " "))
        axis.set_xlabel("Группа")
        axis.set_ylabel("Macro-F1 по присутствующим классам")
        axis.tick_params(axis="x", rotation=35)
        axis.grid(alpha=0.25)
    figure.suptitle(f"Срезы ошибок: {config.name}")
    figure.tight_layout()
    figure.savefig(args.output_dir / "error_slices.png", dpi=180)
    plt.close(figure)

    lowest = per_class.head(20).sort_values("f1", ascending=True)
    figure, axis = plt.subplots(figsize=(8.2, 6.0))
    axis.barh(lowest["app_service"], lowest["f1"], color="#C2410C")
    axis.set_xlabel("F1")
    axis.set_title(f"20 классов с минимальным F1: {config.name}")
    axis.set_xlim(0, 1)
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.output_dir / "lowest_class_f1.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    axis.hist(
        confidence[correct], bins=30, density=True, alpha=0.65,
        label="Верно", color="#0F766E"
    )
    axis.hist(
        confidence[~correct], bins=30, density=True, alpha=0.65,
        label="Ошибка", color="#C2410C"
    )
    axis.set_xlabel("Максимальная вероятность")
    axis.set_ylabel("Плотность")
    axis.set_title(f"Уверенность правильных и ошибочных ответов: {config.name}")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(args.output_dir / "confidence_correct_vs_error.png", dpi=180)
    plt.close(figure)

    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    flat = np.argsort(off_diagonal.ravel())[::-1]
    confusion_rows = []
    for offset in flat:
        count = int(off_diagonal.ravel()[offset])
        if count == 0 or len(confusion_rows) >= 50:
            break
        true_index, predicted_index = np.unravel_index(offset, off_diagonal.shape)
        confusion_rows.append(
            {
                "true_class": classes[true_index],
                "predicted_class": classes[predicted_index],
                "count": count,
                "share_of_true_class": count / max(int(matrix[true_index].sum()), 1),
            }
        )
    pd.DataFrame(confusion_rows).to_csv(args.output_dir / "confusion_pairs.csv", index=False)

    np.save(args.output_dir / "indices.npy", indices.astype(np.int32, copy=False))
    np.save(args.output_dir / "target.npy", target)
    np.save(args.output_dir / "predictions.npy", prediction)
    np.save(args.output_dir / "confidence.npy", confidence)
    np.save(args.output_dir / "margin.npy", margin)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
