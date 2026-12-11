#!/usr/bin/env python3
"""Per-class F1, error slices, confusion pairs and confidence of one neural run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from traffic_detection.data.dataset import make_packet_loader
from traffic_detection.data.splits import load_holdout_split
from traffic_detection.evaluation.error_analysis import flow_properties, slice_metrics, top_confusion_pairs
from traffic_detection.evaluation.metrics import confusion_matrix, f1_from_confusion
from traffic_detection.experiments.run_registry import file_sha256
from traffic_detection.models import load_checkpoint
from traffic_detection.training.loop import collect_predictions


def plot_slices(slices: pd.DataFrame, title: str, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for axis, (name, group) in zip(axes, slices.groupby("slice", sort=False)):
        axis.plot(group["group"], group["macro_f1"], marker="o", color="#0F766E")
        axis.set_title(name.replace("_", " "))
        axis.set_xlabel("Группа")
        axis.set_ylabel("Macro-F1 по присутствующим классам")
        axis.tick_params(axis="x", rotation=35)
        axis.grid(alpha=0.25)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confidence(confidence: np.ndarray, correct: np.ndarray, title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.6))
    axis.hist(confidence[correct], bins=30, density=True, alpha=0.65, label="Верно", color="#0F766E")
    axis.hist(confidence[~correct], bins=30, density=True, alpha=0.65, label="Ошибка", color="#C2410C")
    axis.set_xlabel("Максимальная вероятность")
    axis.set_ylabel("Плотность")
    axis.set_title(title)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--part", choices=["validation", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    output_dir = args.run_dir / f"errors_{args.part}"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.run_dir / "best.pt", device)
    classes = [str(label) for label in checkpoint["labels"]]
    n_classes = len(classes)
    run_name = args.run_dir.name

    indices = load_holdout_split(args.split_dir).part(args.part)
    loader = make_packet_loader(
        args.data_dir,
        indices,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    predictions = collect_predictions(model, loader, device)
    target, prediction = predictions.target.astype(np.int64), predictions.prediction.astype(np.int64)
    matrix = confusion_matrix(target, prediction, n_classes)
    metrics = f1_from_confusion(matrix)
    correct = prediction == target

    packets = np.asarray(np.load(args.data_dir / "train_packets.npy", mmap_mode="r")[indices])
    slices = slice_metrics(flow_properties(packets), target, prediction, n_classes)
    slices.to_csv(output_dir / "error_slices.csv", index=False)
    pd.DataFrame(
        {
            "class_index": np.arange(n_classes),
            "app_service": classes,
            "support": metrics["support"].astype(np.int64),
            "f1": metrics["per_class_f1"],
        }
    ).sort_values("f1").to_csv(output_dir / "per_class_metrics.csv", index=False)
    top_confusion_pairs(matrix, classes).to_csv(output_dir / "confusion_pairs.csv", index=False)
    plot_slices(slices, f"Срезы ошибок: {run_name} ({args.part})", output_dir / "error_slices.png")
    plot_confidence(
        predictions.confidence, correct, f"Уверенность: {run_name}", output_dir / "confidence.png"
    )

    np.save(output_dir / "indices.npy", indices.astype(np.int32))
    np.save(output_dir / "target.npy", predictions.target)
    np.save(output_dir / "predictions.npy", predictions.prediction)
    np.save(output_dir / "confidence.npy", predictions.confidence)
    np.save(output_dir / "margin.npy", predictions.margin)
    summary = {
        "run": run_name,
        "part": args.part,
        "source_checkpoint_sha256": file_sha256(args.run_dir / "best.pt"),
        "rows": int(len(target)),
        **{key: float(metrics[key]) for key in ("macro_f1", "weighted_f1", "accuracy")},
        "mean_confidence_correct": float(predictions.confidence[correct].mean()),
        "mean_confidence_incorrect": float(predictions.confidence[~correct].mean()),
        "mean_margin_correct": float(predictions.margin[correct].mean()),
        "mean_margin_incorrect": float(predictions.margin[~correct].mean()),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
