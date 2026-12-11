"""Fingerprinted run directories.

Each run directory stores ``run_spec.json`` - everything that determines the
result (model config, training config, data split, teacher checkpoint ...)
plus its SHA-256 fingerprint.  A directory is reused only when the requested
specification has exactly the same fingerprint; otherwise :class:`StaleRunError`
is raised instead of silently returning results of a different experiment.
"""

from __future__ import annotations

import enum
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

# Increase when training semantics change so that old results are not reused.
PROTOCOL_VERSION = 2
SPEC_FILE = "run_spec.json"


class RunState(enum.Enum):
    NEW = "new"
    RESUME = "resume"  # same spec, interrupted: continue from last.pt
    COMPLETE = "complete"  # same spec, finished: reuse


class StaleRunError(RuntimeError):
    """The output directory holds results of a different specification."""


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(payload: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flatten(payload: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(payload, dict):
        result: dict[str, Any] = {}
        for key, value in payload.items():
            result.update(_flatten(value, f"{prefix}{key}."))
        return result
    return {prefix.rstrip("."): payload}


def describe_difference(old: dict[str, Any], new: dict[str, Any]) -> str:
    left, right = _flatten(old), _flatten(new)
    lines = [
        f"  {key}: {left.get(key, '<missing>')!r} -> {right.get(key, '<missing>')!r}"
        for key in sorted(set(left) | set(right))
        if left.get(key, "<missing>") != right.get(key, "<missing>")
    ]
    return "\n".join(lines) or "  (identical content, different fingerprint format)"


def prepare_run_directory(run_dir: Path, spec: dict[str, Any], *, overwrite: bool) -> RunState:
    """Validate ``run_dir`` against ``spec`` and decide whether to train, resume or reuse."""

    spec = {"protocol_version": PROTOCOL_VERSION, **spec}
    expected = fingerprint(spec)
    spec_path = run_dir / SPEC_FILE
    has_content = run_dir.exists() and any(run_dir.iterdir())

    if has_content:
        stored = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else None
        if stored is None or stored.get("fingerprint") != expected:
            if not overwrite:
                difference = (
                    "  no run_spec.json (results of an older project version)"
                    if stored is None
                    else describe_difference(stored["spec"], spec)
                )
                raise StaleRunError(
                    f"{run_dir} contains results of a different experiment:\n{difference}\n"
                    "Use another output directory or pass --overwrite."
                )
            shutil.rmtree(run_dir)
        else:
            experiment = run_dir / "experiment.json"
            if (
                experiment.exists()
                and json.loads(experiment.read_text(encoding="utf-8")).get("status") == "complete"
            ):
                return RunState.COMPLETE
            if (run_dir / "last.pt").exists():
                return RunState.RESUME

    run_dir.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(
        json.dumps({"fingerprint": expected, "spec": spec}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return RunState.NEW


def read_fingerprint(run_dir: Path) -> str:
    return json.loads((run_dir / SPEC_FILE).read_text(encoding="utf-8"))["fingerprint"]
