#!/usr/bin/env python3
"""Rows a candidate fixes / breaks relative to the baseline (same rows, same targets)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from traffic_detection.evaluation.error_analysis import compare_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-errors", type=Path, required=True, help="errors_<part> dir of the baseline"
    )
    parser.add_argument("--candidate-errors", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    for name in ("indices.npy", "target.npy"):
        if not np.array_equal(np.load(args.baseline_errors / name), np.load(args.candidate_errors / name)):
            raise ValueError(f"{name} differs: the two runs were evaluated on different rows")
    target = np.load(args.baseline_errors / "target.npy").astype(np.int64)
    comparison = compare_predictions(
        target,
        np.load(args.baseline_errors / "predictions.npy").astype(np.int64),
        np.load(args.candidate_errors / "predictions.npy").astype(np.int64),
        json.loads(args.classes.read_text(encoding="utf-8")),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "paired_summary.json").write_text(
        json.dumps(comparison.summary, indent=2), encoding="utf-8"
    )
    comparison.by_class.to_csv(args.output_dir / "paired_by_class.csv", index=False)
    print(json.dumps(comparison.summary, indent=2))


if __name__ == "__main__":
    main()
