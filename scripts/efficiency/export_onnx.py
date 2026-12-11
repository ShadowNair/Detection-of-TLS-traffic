#!/usr/bin/env python3
"""Export a trained run to ONNX and check that ONNX Runtime gives the same predictions on test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from traffic_detection.data.splits import load_holdout_split
from traffic_detection.efficiency.onnx_export import compare_with_torch, export_onnx
from traffic_detection.evaluation.metrics import confusion_matrix, f1_from_confusion
from traffic_detection.experiments.run_registry import file_sha256
from traffic_detection.models import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=0, help="0 = whole test part")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()

    checkpoint_path = args.run_dir / "best.pt"
    model, checkpoint = load_checkpoint(checkpoint_path, "cpu")
    onnx_path = export_onnx(model, args.run_dir / "model.onnx")

    test = load_holdout_split(args.split_dir).test
    if 0 < args.max_rows < len(test):
        test = np.sort(np.random.default_rng(0).choice(test, size=args.max_rows, replace=False))
    packets = np.asarray(np.load(args.data_dir / "train_packets.npy", mmap_mode="r")[test], dtype=np.int16)
    target = np.asarray(np.load(args.data_dir / "train_labels.npy", mmap_mode="r")[test])

    agreement, prediction = compare_with_torch(model, onnx_path, packets, batch_size=args.batch_size)
    metrics = f1_from_confusion(confusion_matrix(target, prediction, int(checkpoint["num_classes"])))
    report = {
        "source_checkpoint_sha256": file_sha256(checkpoint_path),
        "onnx_sha256": file_sha256(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        **agreement,
        "test_onnxruntime": {key: float(metrics[key]) for key in ("macro_f1", "weighted_f1", "accuracy")},
    }
    (args.run_dir / "onnx_equivalence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
