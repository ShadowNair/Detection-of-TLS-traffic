#!/usr/bin/env python3
"""Final comparison table, Pareto front and the model-selection decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from traffic_detection.efficiency.summary import collect_candidates, select_model


def plot_tradeoff(table, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    for row in table.itertuples():
        color = "#0F766E" if row.meets_quality else "#94A3B8"
        axis.scatter(
            row.throughput_b1, row.macro_f1, s=60 + 25 * row.artifact_mb**0.5, color=color, alpha=0.85
        )
        axis.annotate(
            f"{row.run}/{row.runtime}",
            (row.throughput_b1, row.macro_f1),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xscale("log")
    axis.set_xlabel("CPU throughput, потоков/с (batch 1, 1 поток, end-to-end)")
    axis.set_ylabel("Test macro-F1")
    axis.set_title("Качество и пропускная способность (зелёные проходят порог качества)")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, required=True, help="directory with one sub-directory per run"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-run", required=True)
    parser.add_argument("--max-f1-drop", type=float, default=0.003)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    table, decision = select_model(
        collect_candidates(args.results_dir), reference_run=args.reference_run, max_f1_drop=args.max_f1_drop
    )
    table.to_csv(args.output_dir / "model_comparison.csv", index=False)
    (args.output_dir / "model_comparison.md").write_text(
        table.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8"
    )
    (args.output_dir / "decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_tradeoff(table, args.output_dir / "quality_vs_throughput.png")
    print(table.to_string(index=False))
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
