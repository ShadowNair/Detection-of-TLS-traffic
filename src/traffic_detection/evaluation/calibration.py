"""Expected calibration error of top-1 probabilities."""

from __future__ import annotations

import numpy as np


def expected_calibration_error(
    target: np.ndarray, probability: np.ndarray, bins: int = 15
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    prediction = probability.argmax(axis=1)
    confidence = probability.max(axis=1)
    correct = prediction == target
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_ids = np.minimum(np.digitize(confidence, edges[1:-1]), bins - 1)
    mean_confidence = np.full(bins, np.nan, dtype=np.float64)
    mean_accuracy = np.full(bins, np.nan, dtype=np.float64)
    counts = np.zeros(bins, dtype=np.int64)
    error = 0.0
    for bin_index in range(bins):
        mask = bin_ids == bin_index
        counts[bin_index] = int(mask.sum())
        if counts[bin_index] == 0:
            continue
        mean_confidence[bin_index] = float(confidence[mask].mean())
        mean_accuracy[bin_index] = float(correct[mask].mean())
        error += counts[bin_index] / len(target) * abs(mean_accuracy[bin_index] - mean_confidence[bin_index])
    return float(error), mean_confidence, mean_accuracy, counts
