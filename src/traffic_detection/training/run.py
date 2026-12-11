"""A complete, resumable training run on the shared holdout split."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from ..data.dataset import make_packet_loader
from ..data.sampling import balanced_sample_indices
from ..data.splits import load_holdout_split
from ..experiments.run_registry import RunState, file_sha256, prepare_run_directory, read_fingerprint
from ..models import (
    ModelConfig,
    build_model,
    load_checkpoint,
    multiply_accumulates_per_flow,
    parameter_bytes,
    parameter_count,
)
from .loop import evaluate, train_one_epoch
from .losses import CrossEntropyObjective, DistillationObjective, make_class_weights
from .schedules import OneCycleSchedule, WarmupPlateauSchedule


@dataclass(frozen=True)
class TrainingConfig:
    """All settings that influence the trained weights.

    ``schedule="onecycle"`` trains for exactly ``max_epochs`` (equal-budget
    comparison).  ``schedule="plateau"`` trains until validation macro-F1 has
    not improved by more than ``min_delta`` for ``early_stopping_patience``
    epochs (early stopping), with ``max_epochs`` only as a safety cap.
    """

    schedule: Literal["onecycle", "plateau"]
    max_epochs: int
    batch_size: int = 4096
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.02
    class_weight_alpha: float = 0.25
    max_class_weight: float = 5.0
    warmup_epochs: float = 0.5
    plateau_factor: float = 0.3
    plateau_patience: int = 1
    early_stopping_patience: int = 4
    min_delta: float = 2e-4
    min_lr: float = 1e-5
    cap_per_class: int = 0
    seed: int = 42
    distill_alpha: float = 0.0
    distill_temperature: float = 2.0

    def __post_init__(self) -> None:
        if self.schedule not in ("onecycle", "plateau"):
            raise ValueError(f"Unknown schedule {self.schedule!r}")
        if self.max_epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("max_epochs, batch_size and learning_rate must be positive")
        if self.schedule == "plateau" and self.early_stopping_patience <= self.plateau_patience:
            raise ValueError(
                "early_stopping_patience must exceed plateau_patience, otherwise training "
                "stops before the learning rate is ever reduced"
            )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _evaluate_part(
    model: torch.nn.Module,
    data_dir: Path,
    indices: np.ndarray,
    *,
    batch_size: int,
    workers: int,
    device: torch.device,
    n_classes: int,
) -> dict[str, float]:
    loader = make_packet_loader(
        data_dir,
        indices,
        batch_size=batch_size,
        workers=workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    return evaluate(model, loader, device, n_classes)


def run_training(
    *,
    data_dir: Path,
    split_dir: Path,
    output_dir: Path,
    run_name: str,
    model_config: ModelConfig,
    training: TrainingConfig,
    teacher_checkpoint: Path | None = None,
    evaluate_test: bool = False,
    overwrite: bool = False,
    workers: int = 2,
) -> dict[str, Any]:
    """Train (or resume / reuse) one run and return its ``experiment.json`` content."""

    if (training.distill_alpha > 0) != (teacher_checkpoint is not None):
        raise ValueError("distill_alpha > 0 requires a teacher checkpoint and vice versa")

    split = load_holdout_split(split_dir)
    labels = np.load(data_dir / "train_labels.npy", mmap_mode="r")
    classes = json.loads((data_dir / "classes.json").read_text(encoding="utf-8"))
    n_classes = len(classes)
    if model_config.num_classes != n_classes:
        raise ValueError(f"model has {model_config.num_classes} outputs, data has {n_classes} classes")
    if split.metadata["rows"] != len(labels):
        raise ValueError("split.json was created for a different dataset")

    spec = {
        "run_name": run_name,
        "model": model_config.to_dict(),
        "training": asdict(training),
        "split": split.fingerprint,
        "data": {"rows": int(len(labels)), "classes": n_classes},
        "teacher_sha256": file_sha256(teacher_checkpoint) if teacher_checkpoint else None,
    }
    state = prepare_run_directory(output_dir, spec, overwrite=overwrite)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiment_path = output_dir / "experiment.json"

    if state is RunState.COMPLETE:
        experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
        print(f"[{run_name}] reusing finished run with identical specification")
        if evaluate_test and "test" not in experiment:
            model, _ = load_checkpoint(output_dir / "best.pt", device)
            experiment["test"] = _evaluate_part(
                model,
                data_dir,
                split.test,
                batch_size=training.batch_size,
                workers=workers,
                device=device,
                n_classes=n_classes,
            )
            _write_json(experiment_path, experiment)
        return experiment

    _set_seed(training.seed)
    train_indices = split.train
    if training.cap_per_class > 0:
        local = balanced_sample_indices(
            np.asarray(labels)[train_indices], training.cap_per_class, training.seed
        )
        train_indices = train_indices[local]

    model = build_model(model_config).to(device)
    train_loader = make_packet_loader(
        data_dir,
        train_indices,
        batch_size=training.batch_size,
        workers=workers,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    validation_loader = make_packet_loader(
        data_dir,
        split.validation,
        batch_size=training.batch_size,
        workers=workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    class_weights = torch.as_tensor(
        make_class_weights(
            np.asarray(labels)[train_indices],
            n_classes,
            alpha=training.class_weight_alpha,
            max_weight=training.max_class_weight,
        ),
        dtype=torch.float32,
        device=device,
    )
    if teacher_checkpoint is not None:
        teacher, _ = load_checkpoint(teacher_checkpoint, device)
        objective = DistillationObjective(
            teacher,
            class_weights,
            label_smoothing=training.label_smoothing,
            alpha=training.distill_alpha,
            temperature=training.distill_temperature,
        )
    else:
        objective = CrossEntropyObjective(class_weights, training.label_smoothing)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
    )
    if training.schedule == "onecycle":
        schedule = OneCycleSchedule(
            optimizer,
            max_lr=training.learning_rate,
            epochs=training.max_epochs,
            steps_per_epoch=len(train_loader),
        )
    else:
        schedule = WarmupPlateauSchedule(
            optimizer,
            max_lr=training.learning_rate,
            warmup_steps=int(training.warmup_epochs * len(train_loader)),
            factor=training.plateau_factor,
            patience=training.plateau_patience,
            min_lr=training.min_lr,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    experiment: dict[str, Any] = {
        "status": "running",
        "run_name": run_name,
        "fingerprint": read_fingerprint(output_dir),
        "model": model_config.name,
        "model_config": model_config.to_dict(),
        "training_config": asdict(training),
        "split": split.fingerprint,
        "teacher_checkpoint": str(teacher_checkpoint) if teacher_checkpoint else None,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "train_rows": int(len(train_indices)),
        "validation_rows": int(len(split.validation)),
        "parameter_count": parameter_count(model),
        "parameter_bytes": parameter_bytes(model),
        "macs_per_flow": multiply_accumulates_per_flow(model_config),
        "receptive_field": model_config.receptive_field(),
        "history": [],
        "training_seconds": 0.0,
    }
    best_f1, stale_epochs, start_epoch = -1.0, 0, 1
    if state is RunState.RESUME:
        saved = torch.load(output_dir / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        schedule.load_state_dict(saved["schedule_state"])
        scaler.load_state_dict(saved["scaler_state"])
        experiment = saved["experiment"]
        best_f1, stale_epochs = saved["best_f1"], saved["stale_epochs"]
        start_epoch = experiment["history"][-1]["epoch"] + 1
        print(f"[{run_name}] resuming after epoch {start_epoch - 1}")

    stop_reason = "budget" if training.schedule == "onecycle" else "max_epochs"
    for epoch in range(start_epoch, training.max_epochs + 1):
        started = time.perf_counter()
        train_loss = train_one_epoch(
            model,
            train_loader,
            objective=objective,
            optimizer=optimizer,
            schedule=schedule,
            scaler=scaler,
            device=device,
            description=f"{run_name} {epoch}/{training.max_epochs}",
        )
        metrics = evaluate(model, validation_loader, device, n_classes)
        schedule.after_epoch(metrics["macro_f1"])
        experiment["training_seconds"] += time.perf_counter() - started
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "learning_rate_end": optimizer.param_groups[0]["lr"],
            **metrics,
        }
        experiment["history"].append(row)
        print(json.dumps(row, ensure_ascii=False))

        if metrics["macro_f1"] > best_f1 + training.min_delta:
            stale_epochs = 0
        else:
            stale_epochs += 1
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": model_config.to_dict(),
                    "num_classes": n_classes,
                    "labels": classes,
                    "epoch": epoch,
                    "metrics": row,
                    "fingerprint": experiment["fingerprint"],
                },
                output_dir / "best.pt",
            )
        experiment["best_validation"] = max(experiment["history"], key=lambda item: item["macro_f1"])
        experiment["best_epoch"] = experiment["best_validation"]["epoch"]
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "schedule_state": schedule.state_dict(),
                "scaler_state": scaler.state_dict(),
                "experiment": experiment,
                "best_f1": best_f1,
                "stale_epochs": stale_epochs,
            },
            output_dir / "last.pt",
        )
        _write_json(experiment_path, experiment)
        if training.schedule == "plateau" and stale_epochs >= training.early_stopping_patience:
            stop_reason = "early_stopping"
            break

    experiment["stop_reason"] = stop_reason
    # ``converged`` means only "stopped by early stopping in this schedule"; it is
    # not proof of the architecture's limit.  A run that hit max_epochs (or a
    # fixed one-cycle budget) gives a lower bound on quality.
    experiment["converged"] = stop_reason == "early_stopping"
    experiment["epochs_trained"] = experiment["history"][-1]["epoch"]
    experiment["checkpoint_bytes"] = (output_dir / "best.pt").stat().st_size
    experiment["checkpoint_sha256"] = file_sha256(output_dir / "best.pt")
    if evaluate_test:
        best_model, _ = load_checkpoint(output_dir / "best.pt", device)
        experiment["test"] = _evaluate_part(
            best_model,
            data_dir,
            split.test,
            batch_size=training.batch_size,
            workers=workers,
            device=device,
            n_classes=n_classes,
        )
    experiment["status"] = "complete"
    _write_json(experiment_path, experiment)
    (output_dir / "last.pt").unlink(missing_ok=True)
    return experiment
