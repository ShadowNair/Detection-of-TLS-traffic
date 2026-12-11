import json

import pytest

from traffic_detection.experiments.run_registry import (
    RunState,
    StaleRunError,
    prepare_run_directory,
)


def finish(run_dir):
    (run_dir / "experiment.json").write_text(json.dumps({"status": "complete"}))


def test_identical_spec_is_reused(tmp_path):
    spec = {"model": {"hidden_dim": 96}, "training": {"epochs": 12}}
    assert prepare_run_directory(tmp_path / "run", spec, overwrite=False) is RunState.NEW
    finish(tmp_path / "run")
    assert prepare_run_directory(tmp_path / "run", spec, overwrite=False) is RunState.COMPLETE


def test_changed_spec_is_rejected_with_a_readable_diff(tmp_path):
    run = tmp_path / "run"
    prepare_run_directory(run, {"model": {"hidden_dim": 96}}, overwrite=False)
    finish(run)
    with pytest.raises(StaleRunError, match="model.hidden_dim: 96 -> 80"):
        prepare_run_directory(run, {"model": {"hidden_dim": 80}}, overwrite=False)


def test_overwrite_replaces_old_results(tmp_path):
    run = tmp_path / "run"
    prepare_run_directory(run, {"a": 1}, overwrite=False)
    finish(run)
    assert prepare_run_directory(run, {"a": 2}, overwrite=True) is RunState.NEW
    assert not (run / "experiment.json").exists()


def test_results_without_spec_are_never_reused(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    finish(run)  # e.g. a version-1 run directory
    with pytest.raises(StaleRunError, match="no run_spec.json"):
        prepare_run_directory(run, {"a": 1}, overwrite=False)


def test_interrupted_run_is_resumed(tmp_path):
    run = tmp_path / "run"
    prepare_run_directory(run, {"a": 1}, overwrite=False)
    (run / "last.pt").write_bytes(b"x")
    assert prepare_run_directory(run, {"a": 1}, overwrite=False) is RunState.RESUME
