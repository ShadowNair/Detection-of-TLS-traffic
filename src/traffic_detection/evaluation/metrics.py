"""Confusion matrices and F1 metrics computed from them."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    flat = y_true.astype(np.int64) * n_classes + y_pred.astype(np.int64)
    return np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def f1_from_confusion(cm: np.ndarray) -> dict[str, float | np.ndarray]:
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    denom = support + predicted
    per_class = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    total = support.sum()
    return {
        "macro_f1": float(per_class.mean()),
        "weighted_f1": float(np.dot(per_class, support) / max(total, 1.0)),
        "accuracy": float(tp.sum() / max(total, 1.0)),
        "per_class_f1": per_class,
        "support": support,
    }


def check_class_order(model_classes, n_classes: int, source: str = "model") -> None:
    """Fail if probability columns of a fitted classifier are not ``0 .. n_classes - 1``.

    The ensemble adds CNN and CatBoost probabilities column by column, which is
    only valid when both use the label indices of ``classes.json`` in the same order.
    """

    try:
        observed = [int(value) for value in np.asarray(model_classes).reshape(-1)]
    except (TypeError, ValueError):
        observed = None
    if observed != list(range(n_classes)):
        raise ValueError(
            f"{source} classes are not the label indices 0..{n_classes - 1} in order; "
            "its probability columns cannot be combined with another model"
        )
