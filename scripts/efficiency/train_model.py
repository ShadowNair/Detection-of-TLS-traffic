#!/usr/bin/env python3
"""Train one neural model on the shared split (resumable; reuses identical finished runs)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from traffic_detection.models import PRESET_NAMES, preset, with_overrides
from traffic_detection.training.run import TrainingConfig, run_training


def parse_blocks(text: str) -> tuple[tuple[int, int], ...]:
    """``"3:1,5:1,3:2"`` -> ``((3, 1), (5, 1), (3, 2))`` (kernel:dilation per block)."""

    blocks = []
    for item in text.split(","):
        kernel, dilation = item.split(":")
        blocks.append((int(kernel), int(dilation)))
    return tuple(blocks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_argument_group("paths")
    paths.add_argument("--data-dir", type=Path, required=True)
    paths.add_argument("--split-dir", type=Path, required=True)
    paths.add_argument("--output-dir", type=Path, required=True)
    paths.add_argument("--run-name", help="defaults to the output directory name")

    model = parser.add_argument_group("model (preset + explicit overrides)")
    model.add_argument("--preset", choices=PRESET_NAMES, required=True)
    model.add_argument("--blocks", type=parse_blocks)
    model.add_argument("--conv-type", choices=["dense", "depthwise"])
    model.add_argument("--hidden-dim", type=int)
    model.add_argument("--classifier-dim", type=int)
    model.add_argument("--size-embedding-dim", type=int)
    model.add_argument("--position-embedding-dim", type=int)
    model.add_argument("--direction-embedding-dim", type=int)
    model.add_argument("--dropout", type=float)

    training = parser.add_argument_group("training")
    training.add_argument("--schedule", choices=["onecycle", "plateau"], required=True)
    training.add_argument("--max-epochs", type=int, required=True)
    training.add_argument("--batch-size", type=int, default=4096)
    training.add_argument("--learning-rate", type=float, default=2e-3)
    training.add_argument("--weight-decay", type=float, default=1e-4)
    training.add_argument("--label-smoothing", type=float, default=0.02)
    training.add_argument("--class-weight-alpha", type=float, default=0.25)
    training.add_argument("--max-class-weight", type=float, default=5.0)
    training.add_argument("--early-stopping-patience", type=int, default=4)
    training.add_argument("--min-delta", type=float, default=2e-4)
    training.add_argument("--cap-per-class", type=int, default=0)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--teacher-checkpoint", type=Path)
    training.add_argument("--distill-alpha", type=float, default=0.0)
    training.add_argument("--distill-temperature", type=float, default=2.0)

    run = parser.add_argument_group("run control")
    run.add_argument("--evaluate-test", action="store_true")
    run.add_argument("--overwrite", action="store_true", help="replace results of a different specification")
    run.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    classes = json.loads((args.data_dir / "classes.json").read_text(encoding="utf-8"))
    run_name = args.run_name or args.output_dir.name
    model_config = with_overrides(
        preset(args.preset, len(classes)),
        name=run_name,
        blocks=args.blocks,
        conv_type=args.conv_type,
        hidden_dim=args.hidden_dim,
        classifier_dim=args.classifier_dim,
        size_embedding_dim=args.size_embedding_dim,
        position_embedding_dim=args.position_embedding_dim,
        direction_embedding_dim=args.direction_embedding_dim,
        dropout=args.dropout,
    )
    training = TrainingConfig(
        schedule=args.schedule,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        class_weight_alpha=args.class_weight_alpha,
        max_class_weight=args.max_class_weight,
        early_stopping_patience=args.early_stopping_patience,
        min_delta=args.min_delta,
        cap_per_class=args.cap_per_class,
        seed=args.seed,
        distill_alpha=args.distill_alpha,
        distill_temperature=args.distill_temperature,
    )
    experiment = run_training(
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        run_name=run_name,
        model_config=model_config,
        training=training,
        teacher_checkpoint=args.teacher_checkpoint,
        evaluate_test=args.evaluate_test,
        overwrite=args.overwrite,
        workers=args.workers,
    )
    summary = {
        key: experiment.get(key)
        for key in (
            "run_name",
            "parameter_count",
            "epochs_trained",
            "best_epoch",
            "stop_reason",
            "converged",
            "best_validation",
            "test",
        )
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
