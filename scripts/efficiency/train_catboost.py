#!/usr/bin/env python3
"""Train the classical-ML candidate (CatBoost on flow features) on the shared split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from traffic_detection.training.catboost_run import CatBoostConfig, run_catboost


def main() -> None:
    defaults = CatBoostConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--depth", type=int, default=defaults.depth)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--max-iterations", type=int, default=defaults.max_iterations)
    parser.add_argument("--early-stopping-rounds", type=int, default=defaults.early_stopping_rounds)
    parser.add_argument("--cap-per-class", type=int, default=defaults.cap_per_class)
    parser.add_argument("--validation-rows", type=int, default=defaults.validation_rows)
    parser.add_argument("--task-type", choices=["CPU", "GPU"], default=defaults.task_type)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = CatBoostConfig(
        depth=args.depth,
        learning_rate=args.learning_rate,
        max_iterations=args.max_iterations,
        early_stopping_rounds=args.early_stopping_rounds,
        cap_per_class=args.cap_per_class,
        validation_rows=args.validation_rows,
        task_type=args.task_type,
        seed=args.seed,
    )
    experiment = run_catboost(
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        run_name=args.run_name or args.output_dir.name,
        config=config,
        overwrite=args.overwrite,
    )
    print(json.dumps({k: experiment[k] for k in ("run_name", "trees", "best_validation", "test")}, indent=2))


if __name__ == "__main__":
    main()
