"""Paired model-only / end-to-end latency benchmark."""

from __future__ import annotations

import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .predictors import Predictor
from .timing import latency_summary


def configure_cpu_threads(threads: int) -> None:
    """Pin PyTorch (if installed) to a fixed number of threads before timing."""

    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # can only be set once per process
        pass


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[-1].strip()
    return platform.processor() or "unknown"


def peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(raw / 1024.0 if sys.platform != "darwin" else raw / (1024.0**2))


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    for package in ("torch", "onnxruntime", "catboost"):
        try:
            info[package] = __import__(package).__version__
        except ImportError:
            info[package] = None
    return info


def benchmark_predictor(
    predictor: Predictor,
    packets: np.ndarray,
    row_indices: np.ndarray,
    *,
    batch_sizes: list[int],
    warmup: int,
    repeats: int,
) -> dict[str, list[dict[str, float | int]]]:
    """Time ``predict`` (model-only) and ``read + prepare + predict`` (end-to-end).

    Both durations come from the same repetition (nested timers), so the
    end-to-end time can never be smaller than the model-only time because of
    background noise in another loop.
    """

    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be positive and warmup non-negative")
    results: dict[str, list[dict[str, float | int]]] = {"model_only": [], "end_to_end": []}
    for batch_size in batch_sizes:
        chosen = np.resize(row_indices, batch_size)
        warm_input = predictor.prepare(np.asarray(packets[chosen], dtype=np.int16))
        for _ in range(warmup):
            predictor.predict(warm_input)
        predictor.synchronize()

        model_ms: list[float] = []
        total_ms: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter_ns()
            prepared = predictor.prepare(np.asarray(packets[chosen], dtype=np.int16))
            predictor.synchronize()
            model_started = time.perf_counter_ns()
            predictor.predict(prepared)
            predictor.synchronize()
            finished = time.perf_counter_ns()
            model_ms.append((finished - model_started) / 1e6)
            total_ms.append((finished - started) / 1e6)
        results["model_only"].append(latency_summary(model_ms, batch_size))
        results["end_to_end"].append(latency_summary(total_ms, batch_size))
    return results
