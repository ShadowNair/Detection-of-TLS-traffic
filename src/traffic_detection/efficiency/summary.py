"""Comparison table, Pareto front and the model-selection rule.

Selection rule (taken unchanged from version 1, set before the version-2 runs):

1. quality constraint: ``macro_f1 >= macro_f1(reference) - max_f1_drop``;
2. among candidates that satisfy it, choose the highest CPU end-to-end
   throughput at ``batch_size=1`` (equivalently, the lowest mean latency);
3. p95 latency, artefact size and integration cost are reported next to it
   for a manual decision between near-ties; :func:`select_model` itself
   applies only steps 1-2.

The quality constraint is evaluated on the test part for every candidate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .timing import throughput_flows_per_second


class StaleArtifactError(RuntimeError):
    """A benchmark was measured on a different checkpoint than the one evaluated."""


def _row_for_batch(rows: list[dict[str, Any]], batch_size: int) -> dict[str, Any] | None:
    for row in rows:
        if int(row["batch_size"]) == batch_size:
            return row
    return None


def _throughput(row: dict[str, Any] | None) -> float:
    if row is None:
        return float("nan")
    # Recomputed from the mean so that version-1 files (whose stored field was
    # derived from the median) are interpreted with the same definition.
    return throughput_flows_per_second(int(row["batch_size"]), [float(row["mean_batch_ms"])])


def benchmark_columns(benchmark: dict[str, Any]) -> dict[str, float]:
    e2e = benchmark["end_to_end"]
    one = _row_for_batch(e2e, 1)
    if one is None:
        raise ValueError("benchmark has no batch_size=1 measurement")
    model_one = _row_for_batch(benchmark["model_only"], 1)
    return {
        "e2e_mean_ms": float(one["mean_batch_ms"]),
        "e2e_p50_ms": float(one["p50_batch_ms"]),
        "e2e_p95_ms": float(one["p95_batch_ms"]),
        "e2e_p99_ms": float(one["p99_batch_ms"]),
        "model_mean_ms": float(model_one["mean_batch_ms"]) if model_one else float("nan"),
        "throughput_b1": _throughput(one),
        "throughput_b32": _throughput(_row_for_batch(e2e, 32)),
        "throughput_b256": _throughput(_row_for_batch(e2e, 256)),
    }


def collect_candidates(results_dir: Path, device: str = "cpu") -> pd.DataFrame:
    """One row per (run, runtime) found under ``results_dir/*/``."""

    rows = []
    for experiment_path in sorted(results_dir.glob("*/experiment.json")):
        run_dir = experiment_path.parent
        experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
        if experiment.get("status") != "complete" or "test" not in experiment:
            continue
        for benchmark_path in sorted(run_dir.glob(f"benchmark_*_{device}.json")):
            benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
            runtime = benchmark["runtime"]
            if benchmark["source_checkpoint_sha256"] != experiment["checkpoint_sha256"]:
                raise StaleArtifactError(
                    f"{benchmark_path} was measured on another checkpoint than {run_dir}/experiment.json; "
                    "re-run the benchmark"
                )
            quality = experiment["test"]
            if runtime == "onnxruntime":
                equivalence = json.loads((run_dir / "onnx_equivalence.json").read_text(encoding="utf-8"))
                if equivalence["source_checkpoint_sha256"] != experiment["checkpoint_sha256"]:
                    raise StaleArtifactError(f"{run_dir}/onnx_equivalence.json is stale")
                quality = equivalence["test_onnxruntime"]
            rows.append(
                {
                    "run": experiment["run_name"],
                    "runtime": runtime,
                    "family": experiment.get("family", "neural"),
                    "macro_f1": quality["macro_f1"],
                    "weighted_f1": quality["weighted_f1"],
                    "accuracy": quality["accuracy"],
                    "parameters": experiment.get("parameter_count", np.nan),
                    "artifact_mb": benchmark["artifact_bytes"] / 2**20,
                    "load_ms": benchmark["load_seconds"] * 1000.0,
                    "training_minutes": experiment["training_seconds"] / 60.0,
                    "converged": experiment.get("converged"),
                    **benchmark_columns(benchmark),
                }
            )
    if not rows:
        raise FileNotFoundError(f"No complete runs with benchmarks found in {results_dir}")
    return pd.DataFrame(rows)


def pareto_front(frame: pd.DataFrame) -> np.ndarray:
    """Not dominated in (macro-F1 up, mean batch-1 latency down, artefact size down)."""

    quality = frame["macro_f1"].to_numpy()
    latency = frame["e2e_mean_ms"].to_numpy()
    size = frame["artifact_mb"].to_numpy()
    keep = np.ones(len(frame), dtype=bool)
    for i in range(len(frame)):
        no_worse = (quality >= quality[i]) & (latency <= latency[i]) & (size <= size[i])
        better = (quality > quality[i]) | (latency < latency[i]) | (size < size[i])
        dominated_by = no_worse & better
        dominated_by[i] = False
        keep[i] = not dominated_by.any()
    return keep


def select_model(
    frame: pd.DataFrame, *, reference_run: str, reference_runtime: str = "torch", max_f1_drop: float
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the selection rule; returns the annotated table and the decision."""

    reference = frame[(frame.run == reference_run) & (frame.runtime == reference_runtime)]
    if len(reference) != 1:
        raise ValueError(f"Expected exactly one reference row for {reference_run}/{reference_runtime}")
    reference = reference.iloc[0]
    table = frame.copy()
    table["delta_macro_f1"] = table.macro_f1 - reference.macro_f1
    table["throughput_gain"] = table.throughput_b1 / reference.throughput_b1 - 1.0
    table["p95_ratio"] = table.e2e_p95_ms / reference.e2e_p95_ms
    table["size_ratio"] = table.artifact_mb / reference.artifact_mb
    table["meets_quality"] = table.delta_macro_f1 >= -max_f1_drop
    table["pareto"] = pareto_front(table)
    eligible = table[table.meets_quality]
    winner = eligible.sort_values(["throughput_b1", "macro_f1"], ascending=False).iloc[0]
    decision = {
        "max_f1_drop": max_f1_drop,
        "reference": f"{reference_run}/{reference_runtime}",
        "reference_macro_f1": float(reference.macro_f1),
        "winner": f"{winner.run}/{winner.runtime}",
        "winner_macro_f1": float(winner.macro_f1),
        "winner_delta_macro_f1": float(winner.delta_macro_f1),
        "winner_throughput_gain": float(winner.throughput_gain),
        "winner_p95_ratio": float(winner.p95_ratio),
        "rejected_for_quality": table.loc[~table.meets_quality, "run"].unique().tolist(),
    }
    return table.sort_values(["meets_quality", "throughput_b1"], ascending=False), decision
