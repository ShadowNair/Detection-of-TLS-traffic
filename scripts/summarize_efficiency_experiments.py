#!/usr/bin/env python3
"""Build comparison tables and Pareto plots from experiment artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def batch_one(result: dict[str, object], section: str) -> dict[str, float]:
    rows = result.get(section, [])
    for row in rows:
        if int(row["batch_size"]) == 1:
            return row
    raise ValueError(f"{section} has no batch_size=1 measurement")


def is_pareto(frame: pd.DataFrame) -> np.ndarray:
    quality = frame["macro_f1"].to_numpy()
    latency = frame["e2e_p50_ms"].to_numpy()
    size = frame["checkpoint_mb"].to_numpy()
    keep = np.ones(len(frame), dtype=bool)
    for index in range(len(frame)):
        dominated = (
            (quality >= quality[index])
            & (latency <= latency[index])
            & (size <= size[index])
            & (
                (quality > quality[index])
                | (latency < latency[index])
                | (size < size[index])
            )
        )
        dominated[index] = False
        keep[index] = not dominated.any()
    return keep


def save_scatter(
    frame: pd.DataFrame,
    x: str,
    x_label: str,
    output: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 5.2))
    sizes = 70 + 230 * frame["checkpoint_mb"] / max(frame["checkpoint_mb"].max(), 1e-9)
    for (_, row), point_size in zip(frame.iterrows(), sizes):
        color = "#0F766E" if row["pareto"] else "#94A3B8"
        axis.scatter(row[x], row["macro_f1"], s=point_size, color=color, alpha=0.85)
        axis.annotate(row["model"], (row[x], row["macro_f1"]), xytext=(5, 5), textcoords="offset points")
    axis.set_xlabel(x_label)
    axis.set_ylabel("Macro-F1")
    axis.set_title("Качество и эффективность моделей")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for experiment_path in sorted(args.experiments_dir.glob("*/experiment.json")):
        directory = experiment_path.parent
        benchmark_path = directory / "benchmark_cpu.json"
        if not benchmark_path.exists():
            continue
        experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
        quality = experiment.get("test", experiment["best_validation"])
        model_only = batch_one(benchmark, "model_only")
        end_to_end = batch_one(benchmark, "end_to_end")
        torchscript = benchmark.get("torchscript", {})
        rows.append(
            {
                "model": experiment["model"],
                "quality_split": "test" if "test" in experiment else "validation",
                "macro_f1": quality["macro_f1"],
                "weighted_f1": quality["weighted_f1"],
                "accuracy": quality["accuracy"],
                "parameters": benchmark["parameter_count"],
                "checkpoint_mb": benchmark["checkpoint_bytes"] / (1024.0**2),
                "parameter_mb": benchmark["parameter_bytes"] / (1024.0**2),
                "load_ms": benchmark["load_seconds"] * 1000.0,
                "training_minutes": experiment["training_seconds"] / 60.0,
                "model_p50_ms": model_only["p50_per_flow_ms"],
                "model_p95_ms": model_only["p95_batch_ms"],
                "e2e_p50_ms": end_to_end["p50_per_flow_ms"],
                "e2e_p95_ms": end_to_end["p95_batch_ms"],
                "e2e_p99_ms": end_to_end["p99_batch_ms"],
                "batch1_flows_per_second": end_to_end["throughput_flows_per_second"],
                "peak_rss_mb": benchmark["peak_rss_mb"],
                "torchscript_success": bool(torchscript.get("success", False)),
                "torchscript_mb": torchscript.get("bytes", np.nan) / (1024.0**2),
            }
        )
    if not rows:
        raise FileNotFoundError("No experiment.json + benchmark_cpu.json pairs found")
    frame = pd.DataFrame(rows)
    if frame["quality_split"].nunique() != 1:
        raise ValueError("Do not compare validation and test metrics in one table")
    frame["pareto"] = is_pareto(frame)
    frame = frame.sort_values(["pareto", "macro_f1"], ascending=[False, False])
    frame.to_csv(args.output_dir / "model_comparison.csv", index=False)
    (args.output_dir / "model_comparison.md").write_text(
        frame.to_markdown(index=False, floatfmt=".6f"), encoding="utf-8"
    )
    save_scatter(
        frame,
        "e2e_p50_ms",
        "End-to-end latency, ms/flow (CPU, batch=1)",
        args.output_dir / "quality_vs_latency.png",
    )
    save_scatter(
        frame,
        "checkpoint_mb",
        "Размер checkpoint, MiB",
        args.output_dir / "quality_vs_size.png",
    )
    summary = {
        "quality_split": frame["quality_split"].iloc[0],
        "models": int(len(frame)),
        "pareto_models": frame.loc[frame["pareto"], "model"].tolist(),
        "warning": "A final choice requires an explicit acceptable macro-F1 drop.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
