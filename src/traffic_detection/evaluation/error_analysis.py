"""Where a classifier errs: slices by flow properties, confusion pairs, paired comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import confusion_matrix, f1_from_confusion

INT32_MAX = int(np.iinfo(np.int32).max)
# Right-closed bins: (0, 5], (5, 10], ... ; direction changes use -1 so that 0 is its own bin.
SLICE_EDGES: dict[str, np.ndarray] = {
    "flow_length": np.asarray([0, 5, 10, 15, 20, 25, 30]),
    "total_abs_bytes": np.asarray([0, 1_000, 5_000, 10_000, 20_000, INT32_MAX]),
    "direction_changes": np.asarray([-1, 0, 2, 5, 10, 29]),
}


def flow_properties(packets: np.ndarray) -> dict[str, np.ndarray]:
    """Per-flow length, absolute volume and number of direction changes."""

    values = np.asarray(packets, dtype=np.int32)
    valid = values != 0
    changes = (valid[:, :-1] & valid[:, 1:] & (np.sign(values[:, :-1]) != np.sign(values[:, 1:]))).sum(axis=1)
    return {
        "flow_length": valid.sum(axis=1),
        "total_abs_bytes": np.abs(values).sum(axis=1),
        "direction_changes": changes,
    }


def _bin_label(edges: np.ndarray, index: int) -> str:
    low, high = int(edges[index] + 1), int(edges[index + 1])
    return f">={low}" if high == INT32_MAX else f"{low}-{high}"


def slice_metrics(
    properties: dict[str, np.ndarray], target: np.ndarray, prediction: np.ndarray, n_classes: int
) -> pd.DataFrame:
    """Macro-F1 inside each bin, averaged over the classes present in that bin."""

    rows = []
    for name, edges in SLICE_EDGES.items():
        bucket = np.digitize(properties[name], edges[1:-1], right=True)
        for index in range(len(edges) - 1):
            selected = bucket == index
            if not selected.any():
                continue
            metrics = f1_from_confusion(confusion_matrix(target[selected], prediction[selected], n_classes))
            present = metrics["support"] > 0
            rows.append(
                {
                    "slice": name,
                    "group": _bin_label(edges, index),
                    "rows": int(selected.sum()),
                    "classes_present": int(present.sum()),
                    "macro_f1": float(metrics["per_class_f1"][present].mean()),
                    "accuracy": float(metrics["accuracy"]),
                }
            )
    return pd.DataFrame(rows)


def top_confusion_pairs(matrix: np.ndarray, classes: list[str], limit: int = 50) -> pd.DataFrame:
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    rows = []
    for offset in np.argsort(off_diagonal.ravel())[::-1][:limit]:
        count = int(off_diagonal.ravel()[offset])
        if count == 0:
            break
        true_index, predicted_index = np.unravel_index(offset, off_diagonal.shape)
        rows.append(
            {
                "true_class": classes[true_index],
                "predicted_class": classes[predicted_index],
                "count": count,
                "share_of_true_class": count / max(int(matrix[true_index].sum()), 1),
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class PairedComparison:
    summary: dict[str, float | int]
    by_class: pd.DataFrame


def compare_predictions(
    target: np.ndarray, baseline: np.ndarray, candidate: np.ndarray, classes: list[str]
) -> PairedComparison:
    """Which rows the candidate fixes or breaks relative to the baseline."""

    baseline_correct = baseline == target
    candidate_correct = candidate == target
    fixed = ~baseline_correct & candidate_correct
    regressed = baseline_correct & ~candidate_correct
    summary = {
        "rows": int(len(target)),
        "both_correct": int((baseline_correct & candidate_correct).sum()),
        "candidate_fixes": int(fixed.sum()),
        "candidate_regressions": int(regressed.sum()),
        "both_wrong": int((~baseline_correct & ~candidate_correct).sum()),
        "net_fixed": int(fixed.sum() - regressed.sum()),
        "prediction_disagreement_rate": float((baseline != candidate).mean()),
        "baseline_error_rate": float((~baseline_correct).mean()),
        "candidate_error_rate": float((~candidate_correct).mean()),
    }
    n_classes = len(classes)
    support = np.bincount(target, minlength=n_classes)
    fixes = np.bincount(target[fixed], minlength=n_classes)
    regressions = np.bincount(target[regressed], minlength=n_classes)
    by_class = pd.DataFrame(
        {
            "class_index": np.arange(n_classes),
            "app_service": classes,
            "support": support,
            "candidate_fixes": fixes,
            "candidate_regressions": regressions,
            "net_fixed": fixes - regressions,
        }
    ).sort_values("net_fixed")
    return PairedComparison(summary, by_class)
