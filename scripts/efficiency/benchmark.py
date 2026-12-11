#!/usr/bin/env python3
"""Measure batch 1/32/256 latency and throughput of one run in one runtime."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from traffic_detection.data.splits import load_holdout_split
from traffic_detection.efficiency.benchmark import (
    benchmark_predictor,
    configure_cpu_threads,
    environment_info,
    peak_rss_mb,
)
from traffic_detection.experiments.run_registry import file_sha256


def load_predictor(run_dir: Path, runtime: str, device: str, threads: int):
    """Return ``(predictor, artifact_path, source_checkpoint_sha256)``."""

    if runtime == "torch":
        from traffic_detection.efficiency.predictors import TorchPredictor
        from traffic_detection.models import load_checkpoint

        path = run_dir / "best.pt"
        model, _ = load_checkpoint(path, device)
        return TorchPredictor(model, device), path, file_sha256(path)
    if device != "cpu":
        raise ValueError(f"runtime {runtime} is benchmarked on CPU only")
    if runtime == "onnxruntime":
        from traffic_detection.efficiency.predictors import OnnxRuntimePredictor

        path = run_dir / "model.onnx"
        equivalence = json.loads((run_dir / "onnx_equivalence.json").read_text(encoding="utf-8"))
        if equivalence["onnx_sha256"] != file_sha256(path):
            raise RuntimeError("model.onnx changed after the equivalence check; re-run export_onnx.py")
        return OnnxRuntimePredictor(path, threads), path, equivalence["source_checkpoint_sha256"]
    if runtime == "catboost":
        from traffic_detection.efficiency.predictors import CatBoostPredictor

        path = run_dir / "model.cbm"
        return CatBoostPredictor(path, threads), path, file_sha256(path)
    raise ValueError(f"Unknown runtime {runtime}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--runtime", choices=["torch", "onnxruntime", "catboost"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 256])
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    started = time.perf_counter()
    predictor, artifact, source_sha = load_predictor(args.run_dir, args.runtime, args.device, args.threads)
    load_seconds = time.perf_counter() - started

    packets = np.load(args.data_dir / "train_packets.npy", mmap_mode="r")
    indices = load_holdout_split(args.split_dir).test
    timings = benchmark_predictor(
        predictor,
        packets,
        indices,
        batch_sizes=args.batch_sizes,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    result = {
        "run_dir": str(args.run_dir),
        "runtime": args.runtime,
        "device": args.device,
        "threads": args.threads,
        "timing_design": "paired_model_within_end_to_end",
        "artifact": artifact.name,
        "artifact_bytes": artifact.stat().st_size,
        "artifact_sha256": file_sha256(artifact),
        "source_checkpoint_sha256": source_sha,
        "load_seconds": load_seconds,
        "peak_rss_mb": peak_rss_mb(),
        "environment": environment_info(),
        **timings,
    }
    output = args.run_dir / f"benchmark_{args.runtime}_{args.device}.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in result["end_to_end"]:
        print(
            f"batch {row['batch_size']:>4}: mean {row['mean_batch_ms']:.3f} ms, "
            f"p50 {row['p50_batch_ms']:.3f}, p95 {row['p95_batch_ms']:.3f}, "
            f"throughput {row['throughput_flows_per_second']:.0f} flows/s"
        )


if __name__ == "__main__":
    main()
