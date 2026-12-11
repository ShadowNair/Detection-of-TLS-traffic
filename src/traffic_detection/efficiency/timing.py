"""Latency and throughput statistics.

Definitions used everywhere in the project (code, tables, report):

* **latency** of one call is described by its distribution: ``p50`` (typical),
  ``p95``/``p99`` (tail) and the mean;
* **throughput** is the number of processed flows divided by the total time
  spent processing them: ``batch_size * repeats / sum(batch_times)``, which is
  exactly ``batch_size / mean_batch_time``.

Throughput is deliberately *not* derived from the median: the median ignores how
long the slow calls took, but a server that processes flows one after another
spends that time anyway.  Consequently a model can cut p50 latency by 19 % and
mean latency by only 14 % (throughput +16 %) when its tail is heavier - all
three numbers are correct.
"""

from __future__ import annotations

import numpy as np


def throughput_flows_per_second(batch_size: int, batch_times_ms: np.ndarray | list[float]) -> float:
    """Total flows divided by total measured seconds."""

    times = np.asarray(batch_times_ms, dtype=np.float64)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if times.size == 0 or np.any(times <= 0):
        raise ValueError("batch times must be a non-empty array of positive values")
    return batch_size * times.size / (times.sum() / 1000.0)


def latency_summary(batch_times_ms: list[float], batch_size: int) -> dict[str, float | int]:
    times = np.asarray(batch_times_ms, dtype=np.float64)
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    return {
        "batch_size": batch_size,
        "repeats": int(times.size),
        "mean_batch_ms": float(times.mean()),
        "p50_batch_ms": float(p50),
        "p95_batch_ms": float(p95),
        "p99_batch_ms": float(p99),
        "mean_per_flow_ms": float(times.mean() / batch_size),
        "p50_per_flow_ms": float(p50 / batch_size),
        "throughput_flows_per_second": throughput_flows_per_second(batch_size, times),
    }
