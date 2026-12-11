"""Comparisons of prediction vectors on a held-out part.

Used by ``scripts/main_task/evaluate_holdout.py``: the ensemble weight is chosen on
validation, and everything in this module is computed on test rows only.
"""

from __future__ import annotations

import numpy as np

from .metrics import confusion_matrix, f1_from_confusion


def summary_metrics(target: np.ndarray, prediction: np.ndarray, n_classes: int) -> dict[str, float]:
    metrics = f1_from_confusion(confusion_matrix(target, prediction, n_classes))
    return {key: float(metrics[key]) for key in ("macro_f1", "weighted_f1", "accuracy")}


def paired_bootstrap_macro_f1_delta(
    target: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    n_classes: int,
    *,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, float | int]:
    """macro-F1(a) - macro-F1(b) with a 95 % percentile interval.

    Rows are resampled with replacement, the same rows for both models, so the
    interval describes the difference on this test sample, not retraining noise.
    """

    target = np.asarray(target, dtype=np.int64)
    flat_a = target * n_classes + np.asarray(prediction_a, dtype=np.int64)
    flat_b = target * n_classes + np.asarray(prediction_b, dtype=np.int64)

    def macro_f1(flat: np.ndarray) -> float:
        matrix = np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
        return float(f1_from_confusion(matrix)["macro_f1"])

    result: dict[str, float | int] = {
        "delta": macro_f1(flat_a) - macro_f1(flat_b),
        "resamples": int(n_resamples),
    }
    if n_resamples > 0:
        rng = np.random.default_rng(seed)
        deltas = np.empty(n_resamples, dtype=np.float64)
        for position in range(n_resamples):
            rows = rng.integers(0, len(target), size=len(target))
            deltas[position] = macro_f1(flat_a[rows]) - macro_f1(flat_b[rows])
        low, high = np.percentile(deltas, [2.5, 97.5])
        result["ci95_low"] = float(low)
        result["ci95_high"] = float(high)
    return result


def override_report(
    target: np.ndarray,
    base_prediction: np.ndarray,
    lookup_prediction: np.ndarray,
    n_classes: int,
) -> dict[str, float | int | None]:
    """Effect of replacing model predictions by lookup labels where the lookup answers.

    ``lookup_prediction`` holds ``-1`` for rows without a match.
    """

    target = np.asarray(target, dtype=np.int64)
    base = np.asarray(base_prediction, dtype=np.int64)
    lookup = np.asarray(lookup_prediction, dtype=np.int64)
    covered = lookup >= 0
    combined = np.where(covered, lookup, base)
    changed = covered & (lookup != base)
    covered_rows = int(covered.sum())
    before = summary_metrics(target, base, n_classes)
    after = summary_metrics(target, combined, n_classes)
    return {
        "covered_rows": covered_rows,
        "coverage": float(covered.mean()) if len(covered) else 0.0,
        "lookup_accuracy_on_covered": float((lookup[covered] == target[covered]).mean())
        if covered_rows
        else None,
        "model_accuracy_on_covered": float((base[covered] == target[covered]).mean())
        if covered_rows
        else None,
        "changed_rows": int(changed.sum()),
        "fixed_rows": int((changed & (lookup == target)).sum()),
        "broken_rows": int((changed & (base == target)).sum()),
        "changed_both_wrong_rows": int((changed & (lookup != target) & (base != target)).sum()),
        "macro_f1_before": before["macro_f1"],
        "macro_f1_after": after["macro_f1"],
        "macro_f1_delta": after["macro_f1"] - before["macro_f1"],
        "accuracy_before": before["accuracy"],
        "accuracy_after": after["accuracy"],
    }
