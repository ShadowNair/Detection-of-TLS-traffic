#!/usr/bin/env python3
"""Weights-independent latency study: architectures x runtimes on the local CPU.

Inference time of these networks does not depend on the values of the weights
or of the packet sizes (no data-dependent branches), and CatBoost's oblivious
trees always have exactly ``2**depth`` leaves.  Therefore the *speed* of every
candidate can be measured without the competition data: networks get random
weights, CatBoost is fitted on random features with the real shape (63 features,
252 classes) and the real tree budget.  Quality is NOT measured here - it comes
from the Colab notebook.

The study answers three questions:
1. how much of batch-1 latency is arithmetic and how much is per-operator overhead;
2. whether running the *same* trained network in ONNX Runtime is faster than
   PyTorch eager mode (identical predictions, so identical quality);
3. how fast the classical-ML candidate (feature extraction + CatBoost) is.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import pandas as pd
import torch

from traffic_detection.efficiency.benchmark import (
    benchmark_predictor,
    configure_cpu_threads,
    environment_info,
)
from traffic_detection.efficiency.onnx_export import compare_with_torch, export_onnx
from traffic_detection.efficiency.predictors import CatBoostPredictor, OnnxRuntimePredictor, TorchPredictor
from traffic_detection.features import extract_features
from traffic_detection.models import (
    build_model,
    multiply_accumulates_per_flow,
    parameter_count,
    preset,
    with_overrides,
)

N_CLASSES = 252
# Version-1 finalists (TinyCNN with the width chosen in v1: 80 channels).
NETWORKS = {
    "baseline_cnn": preset("baseline_cnn", N_CLASSES),
    "tiny_cnn_h80": with_overrides(preset("tiny_cnn", N_CLASSES), hidden_dim=80),
    "depthwise_cnn": preset("depthwise_cnn", N_CLASSES),
}
# (depth, trees): a compact model and the main-task configuration.
CATBOOST_SIZES = [(6, 300), (6, 1000), (8, 500)]


def synthetic_packets(rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 31, size=rows)
    sizes = rng.integers(40, 1449, size=(rows, 30)) * np.where(rng.random((rows, 30)) < 0.4, 1, -1)
    sizes[np.arange(30)[None, :] >= lengths[:, None]] = 0
    return sizes.astype(np.int16)


def onnx_node_count(path: Path) -> int:
    return len(onnx.load(str(path)).graph.node)


def ort_optimized_node_count(path: Path) -> int:
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as directory:
        optimized = Path(directory) / "optimized.onnx"
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.optimized_model_filepath = str(optimized)
        ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        return onnx_node_count(optimized)


def torch_operator_count(model: torch.nn.Module, packets: torch.Tensor) -> int:
    """Number of top-level ATen operator calls in one forward pass."""

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        with torch.inference_mode():
            model(packets)
    return sum(
        1 for event in profile.events() if event.name.startswith("aten::") and event.cpu_parent is None
    )


def fit_catboost(depth: int, trees: int, path: Path, base_trees: int = 10) -> None:
    """A CatBoost model with exactly ``trees`` oblivious trees of ``depth``.

    Fitting 1000 multiclass trees on CPU takes ~25 minutes, so ``base_trees``
    trees are fitted and replicated with ``sum_models``.  Evaluation cost depends
    only on the number and depth of trees and the number of classes, which are
    exactly those of a genuinely trained model of this size.
    """

    from catboost import CatBoostClassifier, sum_models

    if trees % base_trees:
        raise ValueError("trees must be a multiple of base_trees")
    features = extract_features(synthetic_packets(N_CLASSES * 4, seed=1))
    labels = np.repeat(np.arange(N_CLASSES), 4)
    model = CatBoostClassifier(
        loss_function="MultiClass",
        depth=depth,
        iterations=base_trees,
        learning_rate=0.1,
        random_seed=0,
        verbose=False,
        thread_count=2,
        allow_writing_files=False,
    )
    model.fit(features, labels)
    combined = sum_models([model] * (trees // base_trees))
    if combined.tree_count_ != trees:
        raise RuntimeError("unexpected number of trees")
    combined.save_model(str(path))


def flatten(name: str, runtime: str, timings: dict, extra: dict) -> list[dict]:
    rows = []
    for mode in ("model_only", "end_to_end"):
        for row in timings[mode]:
            rows.append({"candidate": name, "runtime": runtime, "mode": mode, **row, **extra})
    return rows


def plot(frame: pd.DataFrame, path: Path) -> None:
    batch1 = frame[(frame["mode"] == "end_to_end") & (frame.batch_size == 1)].copy()
    batch1["label"] = (
        batch1.candidate.str.replace("_cnn", "").str.replace("catboost_", "cb ") + "\n" + batch1.runtime
    )
    batch1 = batch1.sort_values("mean_batch_ms", ascending=False)
    colors = {"torch": "#94A3B8", "onnxruntime": "#0F766E", "catboost": "#C2410C"}
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.6, 1]})
    positions = np.arange(len(batch1))
    left.bar(positions, batch1.mean_batch_ms, color=[colors[r] for r in batch1.runtime])
    left.errorbar(
        positions,
        batch1.mean_batch_ms,
        yerr=[np.zeros(len(batch1)), batch1.p95_batch_ms - batch1.mean_batch_ms],
        fmt="none",
        ecolor="#1F2937",
        capsize=3,
        linewidth=1,
    )
    left.set_xticks(positions, batch1.label, fontsize=8, rotation=35, ha="right")
    left.set_ylabel("мс на поток (среднее; ус = p95)")
    left.set_title("End-to-end, batch 1, один поток CPU")
    left.grid(axis="y", alpha=0.25)

    networks = frame[(frame["mode"] == "model_only") & (frame.batch_size == 1) & frame.macs_per_flow.notna()]
    for runtime, group in networks.groupby("runtime"):
        right.scatter(
            group.macs_per_flow / 1e6, group.mean_batch_ms, s=55, color=colors[runtime], label=runtime
        )
        for row in group.itertuples():
            right.annotate(
                row.candidate,
                (row.macs_per_flow / 1e6, row.mean_batch_ms),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7.5,
            )
    right.set_xlabel("Млн умножений-сложений на поток")
    right.set_ylabel("мс, только модель, batch 1")
    right.set_title("Арифметика почти не объясняет задержку eager")
    right.grid(alpha=0.25)
    right.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 256])
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from latency.csv")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot(pd.read_csv(args.output_dir / "latency.csv"), args.output_dir / "latency_batch1.png")
        return
    configure_cpu_threads(1)
    torch.manual_seed(0)

    packets = synthetic_packets(4096, seed=0)
    indices = np.arange(len(packets))
    rows: list[dict] = []
    structure: list[dict] = []
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        for name, config in NETWORKS.items():
            model = build_model(config).eval()
            onnx_path = export_onnx(model, directory / f"{name}.onnx")
            agreement, _ = compare_with_torch(model, onnx_path, packets)
            info = {
                "parameters": parameter_count(model),
                "macs_per_flow": multiply_accumulates_per_flow(config),
                "receptive_field": config.receptive_field(),
                "artifact_bytes": onnx_path.stat().st_size,
            }
            structure.append(
                {
                    "candidate": name,
                    **info,
                    "torch_aten_ops_batch1": torch_operator_count(model, torch.as_tensor(packets[:1])),
                    "onnx_nodes": onnx_node_count(onnx_path),
                    "onnx_nodes_after_ort_optimisation": ort_optimized_node_count(onnx_path),
                    "onnx_max_abs_logit_difference": agreement["max_abs_logit_difference"],
                    "onnx_top1_agreement": agreement["top1_agreement"],
                }
            )
            for predictor in (TorchPredictor(model), OnnxRuntimePredictor(onnx_path, threads=1)):
                timings = benchmark_predictor(
                    predictor,
                    packets,
                    indices,
                    batch_sizes=args.batch_sizes,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                rows.extend(flatten(name, predictor.runtime, timings, info))
                print(name, predictor.runtime, f"{timings['end_to_end'][0]['mean_batch_ms']:.3f} ms")

        for depth, trees in CATBOOST_SIZES:
            name = f"catboost_d{depth}_t{trees}"
            path = directory / f"{name}.cbm"
            started = time.perf_counter()
            fit_catboost(depth, trees, path)
            print(f"{name}: fitted in {time.perf_counter() - started:.0f} s")
            predictor = CatBoostPredictor(path, threads=1)
            timings = benchmark_predictor(
                predictor,
                packets,
                indices,
                batch_sizes=args.batch_sizes,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            info = {
                "parameters": np.nan,
                "macs_per_flow": np.nan,
                "receptive_field": np.nan,
                "artifact_bytes": path.stat().st_size,
            }
            structure.append({"candidate": name, **info})
            rows.extend(flatten(name, "catboost", timings, info))
            print(name, f"{timings['end_to_end'][0]['mean_batch_ms']:.3f} ms")

    features_only = []
    for _ in range(args.repeats):
        started = time.perf_counter_ns()
        extract_features(packets[:1])
        features_only.append((time.perf_counter_ns() - started) / 1e6)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "latency.csv", index=False)
    pd.DataFrame(structure).to_csv(args.output_dir / "structure.csv", index=False)
    (args.output_dir / "environment.json").write_text(
        json.dumps(
            {
                **environment_info(),
                "threads": 1,
                "repeats": args.repeats,
                "warmup": args.warmup,
                "feature_extraction_batch1_mean_ms": float(np.mean(features_only)),
                "feature_extraction_batch1_p50_ms": float(np.median(features_only)),
                "note": "random weights / synthetic CatBoost fit: speed only, no quality",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot(frame, args.output_dir / "latency_batch1.png")
    print(
        frame[(frame["mode"] == "end_to_end")]
        .pivot_table(
            index=["candidate", "runtime"], columns="batch_size", values="throughput_flows_per_second"
        )
        .round(0)
    )


if __name__ == "__main__":
    main()
