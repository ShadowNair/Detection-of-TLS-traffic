import numpy as np
import pytest
import torch

from traffic_detection.models import build_model, preset
from traffic_detection.training.losses import CrossEntropyObjective, DistillationObjective, make_class_weights
from traffic_detection.training.run import TrainingConfig
from traffic_detection.training.schedules import WarmupPlateauSchedule


def test_class_weights_have_mean_one_and_are_capped():
    labels = np.repeat([0, 1, 2], [1000, 100, 1])
    weights = make_class_weights(labels, 3, alpha=0.5, max_weight=5.0)
    assert weights.mean() == pytest.approx(1.0)
    assert weights[0] < weights[1] < weights[2]
    raw = (1000 / np.array([1000, 100, 1])) ** 0.5
    assert weights[2] / weights[0] == pytest.approx(min(raw[2], 5.0) / raw[0])


def test_distillation_with_alpha_zero_equals_cross_entropy():
    torch.manual_seed(0)
    teacher = build_model(preset("tiny_cnn", 5))
    packets = torch.randint(-1500, 1500, (8, 30), dtype=torch.int16)
    target = torch.randint(0, 5, (8,))
    logits = torch.randn(8, 5)
    weights = torch.ones(5)
    hard = CrossEntropyObjective(weights, 0.0)(logits, target, packets)
    distill = DistillationObjective(teacher, weights, label_smoothing=0.0, alpha=0.0, temperature=2.0)
    assert distill(logits, target, packets).item() == pytest.approx(hard.item())


def test_distillation_pulls_towards_teacher():
    torch.manual_seed(0)
    teacher = build_model(preset("tiny_cnn", 5)).eval()
    packets = torch.randint(-1500, 1500, (8, 30), dtype=torch.int16)
    with torch.no_grad():
        teacher_logits = teacher(packets)
    objective = DistillationObjective(teacher, torch.ones(5), label_smoothing=0.0, alpha=1.0, temperature=2.0)
    target = torch.zeros(8, dtype=torch.long)
    assert objective(teacher_logits, target, packets).item() == pytest.approx(0.0, abs=1e-5)
    assert objective(torch.zeros(8, 5), target, packets).item() > 0


def test_plateau_schedule_warms_up_then_reduces():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    schedule = WarmupPlateauSchedule(
        optimizer, max_lr=1.0, warmup_steps=4, factor=0.5, patience=0, min_lr=0.01
    )
    lrs = []
    for _ in range(4):
        schedule.after_batch()
        lrs.append(optimizer.param_groups[0]["lr"])
    assert lrs == [0.25, 0.5, 0.75, 1.0]
    schedule.after_epoch(0.9)
    schedule.after_epoch(0.8)  # no improvement -> halve
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.5)


def test_early_stopping_must_allow_at_least_one_lr_reduction():
    with pytest.raises(ValueError):
        TrainingConfig(schedule="plateau", max_epochs=10, plateau_patience=2, early_stopping_patience=2)
