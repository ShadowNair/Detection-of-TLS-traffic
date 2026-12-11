"""Readers for the artefacts of the first Colab run (``docs/assets/efficiency/v1_colab``).

That run used the previous code version.  Its raw benchmark files are kept
unchanged; note that their ``throughput_flows_per_second`` field was computed by
the old code as ``batch / p50``.  Everything here recomputes throughput from the
recorded ``mean_batch_ms`` (see :mod:`traffic_detection.efficiency.timing`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..efficiency.summary import benchmark_columns
from ..models import ModelConfig, build_model, parameter_count

V1_MODELS = ("baseline_cnn", "tiny_cnn", "depthwise_cnn")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def final_table(v1_dir: Path) -> pd.DataFrame:
    rows = []
    for name in V1_MODELS:
        run = v1_dir / "final" / name
        experiment = _read(run / "experiment.json")
        cpu = _read(run / "benchmark_cpu.json")
        gpu = _read(run / "benchmark_gpu.json")
        gpu_256 = next(row for row in gpu["end_to_end"] if row["batch_size"] == 256)
        rows.append(
            {
                "model": name,
                "test_macro_f1": experiment["test"]["macro_f1"],
                "test_accuracy": experiment["test"]["accuracy"],
                "parameters": experiment["parameter_count"],
                "checkpoint_mib": experiment["checkpoint_bytes"] / 2**20,
                "training_minutes": experiment["training_seconds"] / 60,
                "best_epoch": experiment["best_epoch"],
                "epochs": experiment["training_config"]["epochs"],
                **benchmark_columns(cpu),
                "gpu_throughput_b256": 256 * 1000.0 / gpu_256["mean_batch_ms"],
            }
        )
    return pd.DataFrame(rows)


def histories(v1_dir: Path) -> pd.DataFrame:
    frames = []
    for name in V1_MODELS:
        experiment = _read(v1_dir / "final" / name / "experiment.json")
        frame = pd.DataFrame(experiment["history"])
        frame["model"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def integrity_check(v1_dir: Path) -> pd.DataFrame:
    """Rebuild each recorded config with the current code and compare parameter counts.

    Version 1 could ignore overrides of ``baseline_cnn``; if that had happened
    the recorded config would not reproduce the recorded parameter count.
    """

    rows = []
    for name in V1_MODELS:
        experiment = _read(v1_dir / "final" / name / "experiment.json")
        config = ModelConfig.from_dict(experiment["model_config"])
        rebuilt = parameter_count(build_model(config))
        rows.append(
            {
                "model": name,
                "recorded_parameters": experiment["parameter_count"],
                "rebuilt_from_config": rebuilt,
                "config_matches_weights": rebuilt == experiment["parameter_count"],
            }
        )
    return pd.DataFrame(rows)
