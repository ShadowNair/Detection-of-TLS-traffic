#!/usr/bin/env python3
"""Compare paired errors of a baseline and one deployment candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_indices = np.load(args.baseline_dir / "indices.npy")
    candidate_indices = np.load(args.candidate_dir / "indices.npy")
    if not np.array_equal(baseline_indices, candidate_indices):
        raise ValueError("Models were evaluated on different rows")
    baseline_target = np.load(args.baseline_dir / "target.npy")
    candidate_target = np.load(args.candidate_dir / "target.npy")
    if not np.array_equal(baseline_target, candidate_target):
        raise ValueError("Targets differ between evaluations")
    baseline = np.load(args.baseline_dir / "predictions.npy")
    candidate = np.load(args.candidate_dir / "predictions.npy")
    classes = json.loads(args.classes.read_text(encoding="utf-8"))

    baseline_correct = baseline == baseline_target
    candidate_correct = candidate == baseline_target
    fixed = ~baseline_correct & candidate_correct
    regressed = baseline_correct & ~candidate_correct
    both_wrong = ~baseline_correct & ~candidate_correct
    summary = {
        "rows": int(len(baseline_target)),
        "both_correct": int((baseline_correct & candidate_correct).sum()),
        "candidate_fixes": int(fixed.sum()),
        "candidate_regressions": int(regressed.sum()),
        "both_wrong": int(both_wrong.sum()),
        "net_fixed": int(fixed.sum() - regressed.sum()),
        "prediction_disagreement_rate": float((baseline != candidate).mean()),
        "baseline_error_rate": float((~baseline_correct).mean()),
        "candidate_error_rate": float((~candidate_correct).mean()),
    }
    (args.output_dir / "paired_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = []
    for class_index, label in enumerate(classes):
        selected = baseline_target == class_index
        rows.append(
            {
                "class_index": class_index,
                "app_service": label,
                "support": int(selected.sum()),
                "candidate_fixes": int((fixed & selected).sum()),
                "candidate_regressions": int((regressed & selected).sum()),
                "net_fixed": int((fixed & selected).sum() - (regressed & selected).sum()),
            }
        )
    pd.DataFrame(rows).sort_values("net_fixed").to_csv(
        args.output_dir / "paired_by_class.csv", index=False
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
