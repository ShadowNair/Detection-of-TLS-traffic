"""Class weights and training objectives."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def make_class_weights(labels: np.ndarray, n_classes: int, *, alpha: float, max_weight: float) -> np.ndarray:
    """Smoothed inverse-frequency weights ``(max_count / count) ** alpha``, capped, mean one.

    ``alpha=0`` gives uniform weights, ``alpha=1`` full inverse frequency.  The
    value 0.25 used in this project was inherited from the main task and was
    not tuned: with the 95:1 imbalance of the full train part the
    rarest class gets about 3.1 times the weight of the most frequent one
    instead of 95 times (after normalisation its weight is about 1.7).  The
    weights are computed on the rows actually used for training.
    """

    counts = np.bincount(np.asarray(labels), minlength=n_classes).astype(np.float64)
    weights = (counts.max() / np.maximum(counts, 1.0)) ** alpha
    weights = np.minimum(weights, max_weight)
    return weights / weights.mean()


class CrossEntropyObjective:
    """Weighted cross-entropy with label smoothing."""

    def __init__(self, class_weights: torch.Tensor, label_smoothing: float) -> None:
        self.loss = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    def __call__(self, logits: torch.Tensor, target: torch.Tensor, packets: torch.Tensor) -> torch.Tensor:
        return self.loss(logits, target)


class DistillationObjective:
    """Hinton-style knowledge distillation from a frozen teacher network.

    ``loss = (1 - alpha) * CE(student, labels) + alpha * T^2 * KL(teacher_T || student_T)``.
    The soft targets carry the teacher's similarity structure between the 252
    classes (e.g. ``93`` vs ``343``), which a hard label does not.
    """

    def __init__(
        self,
        teacher: nn.Module,
        class_weights: torch.Tensor,
        *,
        label_smoothing: float,
        alpha: float,
        temperature: float,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.teacher = teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.hard = CrossEntropyObjective(class_weights, label_smoothing)
        self.alpha = alpha
        self.temperature = temperature

    def __call__(self, logits: torch.Tensor, target: torch.Tensor, packets: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            teacher_logits = self.teacher(packets)
        t = self.temperature
        soft = F.kl_div(
            F.log_softmax(logits.float() / t, dim=1),
            F.softmax(teacher_logits.float() / t, dim=1),
            reduction="batchmean",
        ) * (t * t)
        return (1.0 - self.alpha) * self.hard(logits, target, packets) + self.alpha * soft
