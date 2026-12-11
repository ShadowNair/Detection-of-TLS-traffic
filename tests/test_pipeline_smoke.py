"""End-to-end run of the efficiency pipeline on a small synthetic dataset.

Checks that the command-line tools fit together exactly as the Colab notebook
calls them: data preparation, split, training (both schedules, reuse of a finished
run, stale detection, distillation), CatBoost, ONNX export, benchmarks, error analysis and
the final summary.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLASSES = 6


def write_synthetic_csv(path: Path, rows: int, *, with_labels: bool, seed: int) -> None:
    rng = np.random.default_rng(seed)
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["app_service" if with_labels else "id", *[f"tcp_len_{i}" for i in range(1, 31)]])
        for row in range(rows):
            label = row % CLASSES
            length = int(rng.integers(3 + label, 31))
            sizes = rng.integers(40, 300, size=length) + 200 * label
            signs = np.where(rng.random(length) < 0.3 + 0.1 * label, 1, -1)
            packets = [str(int(v)) for v in sizes * signs] + [""] * (30 - length)
            writer.writerow([f"app{label}" if with_labels else row, *packets])


def run(script: str, *args: object) -> subprocess.CompletedProcess:
    command = [sys.executable, str(ROOT / "scripts" / script), *map(str, args)]
    return subprocess.run(command, check=True, capture_output=True, text=True)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("pipeline")
    raw, prepared, split = base / "raw", base / "prepared", base / "split"
    raw.mkdir()
    write_synthetic_csv(raw / "train.csv", 3000, with_labels=True, seed=0)
    write_synthetic_csv(raw / "test.csv", 200, with_labels=False, seed=1)
    run("data/prepare_data.py", "--input-dir", raw, "--output-dir", prepared)
    run(
        "efficiency/make_split.py",
        "--data-dir",
        prepared,
        "--output-dir",
        split,
        "--validation-size",
        "0.15",
        "--test-size",
        "0.15",
    )
    return {"base": base, "prepared": prepared, "split": split, "results": base / "results"}


def train(ws, name, *extra):
    return run(
        "efficiency/train_model.py",
        "--data-dir",
        ws["prepared"],
        "--split-dir",
        ws["split"],
        "--output-dir",
        ws["results"] / name,
        "--batch-size",
        "256",
        "--workers",
        "0",
        *extra,
    )


def test_full_pipeline(workspace):
    ws = workspace
    train(
        ws,
        "baseline",
        "--preset",
        "baseline_cnn",
        "--schedule",
        "onecycle",
        "--max-epochs",
        "2",
        "--evaluate-test",
    )
    baseline = json.loads((ws["results"] / "baseline" / "experiment.json").read_text())
    assert baseline["status"] == "complete" and baseline["stop_reason"] == "budget"
    assert not baseline["converged"] and "test" in baseline

    # Same command again: reused, not retrained.
    again = train(
        ws,
        "baseline",
        "--preset",
        "baseline_cnn",
        "--schedule",
        "onecycle",
        "--max-epochs",
        "2",
        "--evaluate-test",
    )
    assert "reusing finished run" in again.stdout

    # Changed setting, same directory: refused instead of silently reusing old results.
    with pytest.raises(subprocess.CalledProcessError) as error:
        train(
            ws,
            "baseline",
            "--preset",
            "baseline_cnn",
            "--hidden-dim",
            "32",
            "--schedule",
            "onecycle",
            "--max-epochs",
            "2",
        )
    assert "model.hidden_dim: 96 -> 32" in error.value.stderr

    # Overrides of the baseline preset are really applied.
    train(
        ws,
        "baseline_h32",
        "--preset",
        "baseline_cnn",
        "--hidden-dim",
        "32",
        "--schedule",
        "onecycle",
        "--max-epochs",
        "1",
    )
    small = json.loads((ws["results"] / "baseline_h32" / "experiment.json").read_text())
    assert small["parameter_count"] < baseline["parameter_count"]
    assert small["model_config"]["hidden_dim"] == 32

    # Plateau schedule stops by itself (patience 2, generous epoch cap).
    train(
        ws,
        "tiny",
        "--preset",
        "tiny_cnn",
        "--schedule",
        "plateau",
        "--max-epochs",
        "40",
        "--early-stopping-patience",
        "2",
        "--min-delta",
        "0.5",
        "--evaluate-test",
    )
    tiny = json.loads((ws["results"] / "tiny" / "experiment.json").read_text())
    assert tiny["stop_reason"] == "early_stopping" and tiny["converged"]
    assert tiny["epochs_trained"] == 3

    # Knowledge distillation from the baseline.
    train(
        ws,
        "tiny_kd",
        "--preset",
        "tiny_cnn",
        "--schedule",
        "onecycle",
        "--max-epochs",
        "1",
        "--teacher-checkpoint",
        ws["results"] / "baseline" / "best.pt",
        "--distill-alpha",
        "0.5",
        "--evaluate-test",
    )

    run(
        "efficiency/train_catboost.py",
        "--data-dir",
        ws["prepared"],
        "--split-dir",
        ws["split"],
        "--output-dir",
        ws["results"] / "catboost",
        "--task-type",
        "CPU",
        "--max-iterations",
        "30",
        "--depth",
        "4",
        "--cap-per-class",
        "200",
    )

    for name in ("baseline", "tiny"):
        run(
            "efficiency/export_onnx.py",
            "--data-dir",
            ws["prepared"],
            "--split-dir",
            ws["split"],
            "--run-dir",
            ws["results"] / name,
        )
        equivalence = json.loads((ws["results"] / name / "onnx_equivalence.json").read_text())
        assert equivalence["top1_agreement"] == 1.0
    benchmarks = [
        ("baseline", "torch"),
        ("baseline", "onnxruntime"),
        ("tiny", "torch"),
        ("tiny", "onnxruntime"),
        ("catboost", "catboost"),
    ]
    for name, runtime in benchmarks:
        run(
            "efficiency/benchmark.py",
            "--data-dir",
            ws["prepared"],
            "--split-dir",
            ws["split"],
            "--run-dir",
            ws["results"] / name,
            "--runtime",
            runtime,
            "--warmup",
            "2",
            "--repeats",
            "10",
        )

    for name in ("baseline", "tiny"):
        run(
            "efficiency/analyze_errors.py",
            "--data-dir",
            ws["prepared"],
            "--split-dir",
            ws["split"],
            "--run-dir",
            ws["results"] / name,
            "--part",
            "validation",
            "--workers",
            "0",
        )
    run(
        "efficiency/compare_errors.py",
        "--baseline-errors",
        ws["results"] / "baseline" / "errors_validation",
        "--candidate-errors",
        ws["results"] / "tiny" / "errors_validation",
        "--classes",
        ws["prepared"] / "classes.json",
        "--output-dir",
        ws["results"] / "paired",
    )

    summary_dir = ws["base"] / "summary"
    run(
        "efficiency/summarize.py",
        "--results-dir",
        ws["results"],
        "--output-dir",
        summary_dir,
        "--reference-run",
        "baseline",
        "--max-f1-drop",
        "1.0",
    )
    decision = json.loads((summary_dir / "decision.json").read_text())
    assert decision["reference"] == "baseline/torch"
    assert (summary_dir / "quality_vs_throughput.png").exists()


def test_stale_benchmark_is_detected(workspace):
    ws = workspace
    benchmark_path = ws["results"] / "baseline" / "benchmark_torch_cpu.json"
    if not benchmark_path.exists():
        pytest.skip("depends on test_full_pipeline")
    data = json.loads(benchmark_path.read_text())
    data["source_checkpoint_sha256"] = "0" * 64
    benchmark_path.write_text(json.dumps(data))
    with pytest.raises(subprocess.CalledProcessError) as error:
        run(
            "efficiency/summarize.py",
            "--results-dir",
            ws["results"],
            "--output-dir",
            ws["base"] / "s2",
            "--reference-run",
            "baseline",
        )
    assert "re-run the benchmark" in error.value.stderr
