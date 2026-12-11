"""One training epoch and evaluation passes."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from ..evaluation.metrics import confusion_matrix, f1_from_confusion
from .schedules import LearningRateSchedule

Objective = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    *,
    objective: Objective,
    optimizer: torch.optim.Optimizer,
    schedule: LearningRateSchedule,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    description: str,
) -> float:
    """Mixed-precision epoch (AMP only on CUDA); returns the mean training loss."""

    model.train()
    loss_sum = 0.0
    seen = 0
    progress = tqdm(loader, desc=description)
    for packets, target in progress:
        packets = packets.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            loss = objective(model(packets), target, packets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.after_batch()
        loss_sum += float(loss.detach()) * len(packets)
        seen += len(packets)
        progress.set_postfix(loss=f"{loss_sum / max(seen, 1):.4f}")
    return loss_sum / max(seen, 1)


def evaluate(model: nn.Module, loader: Iterable, device: torch.device, n_classes: int) -> dict[str, float]:
    """Macro-F1, weighted-F1 and accuracy over a labelled loader."""

    model.eval()
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    with torch.inference_mode():
        for packets, target in tqdm(loader, desc="evaluation", leave=False):
            prediction = model(packets.to(device, non_blocking=True)).argmax(dim=1).cpu().numpy()
            matrix += confusion_matrix(target.numpy(), prediction, n_classes)
    metrics = f1_from_confusion(matrix)
    return {key: float(metrics[key]) for key in ("macro_f1", "weighted_f1", "accuracy")}


@dataclass(frozen=True)
class Predictions:
    target: np.ndarray
    prediction: np.ndarray
    confidence: np.ndarray  # top-1 probability
    margin: np.ndarray  # top-1 minus top-2 probability


def collect_predictions(model: nn.Module, loader: Iterable, device: torch.device) -> Predictions:
    model.eval()
    parts: dict[str, list[np.ndarray]] = {"target": [], "prediction": [], "confidence": [], "margin": []}
    with torch.inference_mode():
        for packets, target in tqdm(loader, desc="predictions", leave=False):
            probability = torch.softmax(model(packets.to(device, non_blocking=True)).float(), dim=1)
            top = probability.topk(k=2, dim=1)
            parts["target"].append(target.numpy().astype(np.int16))
            parts["prediction"].append(top.indices[:, 0].cpu().numpy().astype(np.int16))
            parts["confidence"].append(top.values[:, 0].cpu().numpy().astype(np.float32))
            parts["margin"].append((top.values[:, 0] - top.values[:, 1]).cpu().numpy().astype(np.float32))
    return Predictions(**{key: np.concatenate(value) for key, value in parts.items()})


def predict_labels(model: nn.Module, loader: Iterable, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Targets and top-1 predictions (int16) for a labelled loader."""

    model.eval()
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for packets, target in tqdm(loader, desc="predictions", leave=False):
            predictions.append(
                model(packets.to(device, non_blocking=True)).argmax(dim=1).cpu().numpy().astype(np.int16)
            )
            targets.append(target.numpy().astype(np.int16))
    return np.concatenate(targets), np.concatenate(predictions)
