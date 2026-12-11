"""Learning-rate schedules with a common per-batch / per-epoch interface."""

from __future__ import annotations

from typing import Any, Protocol

import torch


class LearningRateSchedule(Protocol):
    def after_batch(self) -> None: ...
    def after_epoch(self, validation_metric: float) -> None: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...


class OneCycleSchedule:
    """Fixed-budget schedule: the LR anneals to ~0 exactly at ``epochs``.

    Because the learning rate keeps decreasing until the last step, the best
    validation epoch is almost always the last one.  Use it to compare models
    at an *equal training budget*, not to find where a model stops improving.
    """

    def __init__(
        self, optimizer: torch.optim.Optimizer, *, max_lr: float, epochs: int, steps_per_epoch: int
    ) -> None:
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=0.1
        )

    def after_batch(self) -> None:
        self.scheduler.step()

    def after_epoch(self, validation_metric: float) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return self.scheduler.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.scheduler.load_state_dict(state)


class WarmupPlateauSchedule:
    """Linear warm-up, then reduce the LR when validation macro-F1 stops growing.

    The schedule does not depend on a planned number of epochs, so training
    can run until early stopping decides that the model has converged.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        max_lr: float,
        warmup_steps: int,
        factor: float,
        patience: int,
        min_lr: float,
    ) -> None:
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.warmup_steps = max(1, warmup_steps)
        self.step_index = 0
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=factor, patience=patience, min_lr=min_lr
        )
        self._set_lr(max_lr / self.warmup_steps)

    def _set_lr(self, value: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = value

    def after_batch(self) -> None:
        self.step_index += 1
        if self.step_index <= self.warmup_steps:
            self._set_lr(self.max_lr * self.step_index / self.warmup_steps)

    def after_epoch(self, validation_metric: float) -> None:
        if self.step_index >= self.warmup_steps:
            self.plateau.step(validation_metric)

    def state_dict(self) -> dict[str, Any]:
        return {"step_index": self.step_index, "plateau": self.plateau.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_index = int(state["step_index"])
        self.plateau.load_state_dict(state["plateau"])
