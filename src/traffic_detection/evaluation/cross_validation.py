"""Aggregation of K-fold results."""

from __future__ import annotations

import numpy as np


def summarize_folds(
    fold_rows: list[dict[str, float | int]],
    metric_names: tuple[str, ...] = ("macro_f1", "weighted_f1", "accuracy"),
) -> dict[str, dict[str, float]]:
    """Calculate mean, sample standard deviation and range across folds."""

    if len(fold_rows) < 2:
        raise ValueError("At least two folds are required")
    summary: dict[str, dict[str, float]] = {}
    for name in metric_names:
        values = np.asarray([float(row[name]) for row in fold_rows], dtype=np.float64)
        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return summary
