#!/usr/bin/env python3
"""Measure repeatable model-only and end-to-end inference efficiency."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from traffic_detection.experiment_models import (
    build_model,
    config_from_checkpoint,
    parameter_bytes,
    parameter_count,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 256])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--export-torchscript", type=Path)
    return parser.parse_args()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def timing_summary(milliseconds: list[float], batch_size: int) -> dict[str, float | int]:
    p50 = percentile(milliseconds, 50)
    return {
        "batch_size": batch_size,
        "repeats": len(milliseconds),
        "p50_batch_ms": p50,
        "p95_batch_ms": percentile(milliseconds, 95),
        "p99_batch_ms": percentile(milliseconds, 99),
        "mean_batch_ms": statistics.fmean(milliseconds),
        "p50_per_flow_ms": p50 / batch_size,
        "throughput_flows_per_second": batch_size * 1000.0 / max(p50, 1e-12),
    }


def peak_rss_mb() -> float:
    # Linux reports KiB; macOS reports bytes.  The project and Colab run Linux.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(raw / 1024.0 if sys.platform != "darwin" else raw / (1024.0**2))


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[-1].strip()
    return platform.processor() or "unknown"


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmark requested but CUDA is unavailable")
    if args.cpu_threads < 1 or args.repeats < 1 or args.warmup < 0:
        raise ValueError("invalid thread/repeat/warmup setting")
    torch.set_num_threads(args.cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = torch.device(args.device)

    load_started = time.perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(checkpoint)
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    synchronize(device)
    load_seconds = time.perf_counter() - load_started
    rss_after_load = peak_rss_mb()

    packets = np.load(args.data_dir / "train_packets.npy", mmap_mode="r")
    indices = np.load(args.split_dir / "test_indices.npy")
    if not len(indices):
        raise ValueError("test split is empty")
    results: dict[str, object] = {
        "model": config.name,
        "model_config": config.to_dict(),
        "device": str(device),
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": args.cpu_threads,
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "parameter_count": parameter_count(model),
        "parameter_bytes": parameter_bytes(model),
        "load_seconds": load_seconds,
        "peak_rss_after_load_mb": rss_after_load,
        "model_only": [],
        "end_to_end": [],
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for batch_size in args.batch_sizes:
            chosen = np.resize(indices, batch_size)
            numpy_batch = np.asarray(packets[chosen], dtype=np.int16).copy()
            tensor_batch = torch.as_tensor(numpy_batch, device=device)
            for _ in range(args.warmup):
                model(tensor_batch)
            synchronize(device)

            model_times: list[float] = []
            for _ in range(args.repeats):
                started = time.perf_counter_ns()
                model(tensor_batch)
                synchronize(device)
                model_times.append((time.perf_counter_ns() - started) / 1e6)
            results["model_only"].append(timing_summary(model_times, batch_size))

            end_to_end_times: list[float] = []
            for _ in range(args.repeats):
                started = time.perf_counter_ns()
                batch = np.asarray(packets[chosen], dtype=np.int16).copy()
                tensor = torch.as_tensor(batch).to(device)
                model(tensor)
                synchronize(device)
                end_to_end_times.append((time.perf_counter_ns() - started) / 1e6)
            results["end_to_end"].append(timing_summary(end_to_end_times, batch_size))

    results["peak_rss_mb"] = peak_rss_mb()
    if device.type == "cuda":
        results["peak_cuda_allocated_mb"] = torch.cuda.max_memory_allocated(device) / (1024.0**2)

    if args.export_torchscript:
        try:
            args.export_torchscript.parent.mkdir(parents=True, exist_ok=True)
            example = torch.zeros((1, 30), dtype=torch.int16, device=device)
            traced = torch.jit.trace(model, example)
            traced.save(str(args.export_torchscript))
            results["torchscript"] = {
                "success": True,
                "path": str(args.export_torchscript),
                "bytes": args.export_torchscript.stat().st_size,
            }
        except Exception as error:  # Exportability is itself an experiment result.
            results["torchscript"] = {
                "success": False,
                "error": f"{type(error).__name__}: {error}",
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
