import numpy as np
import pytest

from traffic_detection.efficiency.summary import pareto_front, select_model
from traffic_detection.efficiency.timing import latency_summary, throughput_flows_per_second


def test_throughput_uses_total_time_not_median():
    # Three batches of two flows take 1, 1 and 10 ms: 6 flows / 0.012 s = 500 flows/s.
    # The median (1 ms) would suggest 2000 flows/s.
    assert throughput_flows_per_second(2, [1.0, 1.0, 10.0]) == pytest.approx(500.0)
    summary = latency_summary([1.0, 1.0, 10.0], batch_size=2)
    assert summary["throughput_flows_per_second"] == pytest.approx(2 * 1000.0 / summary["mean_batch_ms"])
    assert summary["p50_batch_ms"] == pytest.approx(1.0)


def test_throughput_rejects_invalid_input():
    with pytest.raises(ValueError):
        throughput_flows_per_second(0, [1.0])
    with pytest.raises(ValueError):
        throughput_flows_per_second(1, [])


def make_table():
    import pandas as pd

    return pd.DataFrame(
        {
            "run": ["base", "base", "tiny", "boost"],
            "runtime": ["torch", "onnxruntime", "torch", "catboost"],
            "macro_f1": [0.945, 0.945, 0.933, 0.910],
            "e2e_mean_ms": [1.9, 0.3, 1.6, 0.25],
            "e2e_p95_ms": [2.1, 0.35, 2.4, 0.3],
            "artifact_mb": [1.4, 1.4, 0.75, 60.0],
            "throughput_b1": [1000 / 1.9, 1000 / 0.3, 1000 / 1.6, 1000 / 0.25],
        }
    )


def test_selection_rule_applies_quality_constraint_first():
    table, decision = select_model(make_table(), reference_run="base", max_f1_drop=0.003)
    assert decision["winner"] == "base/onnxruntime"
    assert set(decision["rejected_for_quality"]) == {"tiny", "boost"}
    loose, decision = select_model(make_table(), reference_run="base", max_f1_drop=0.05)
    assert decision["winner"] == "boost/catboost"


def test_pareto_front():
    keep = pareto_front(make_table())
    # base/torch is dominated by base/onnxruntime (same quality and size, faster).
    assert keep.tolist() == [False, True, True, True]
    assert isinstance(keep, np.ndarray)
