"""One immutable stratified train/validation/test split shared by all experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SPLIT_PARTS = ("train", "validation", "test")


def indices_digest(indices: np.ndarray) -> str:
    """SHA-256 of an index array; used to prove that runs share the same rows."""

    return hashlib.sha256(np.asarray(indices, dtype=np.int32).tobytes()).hexdigest()


@dataclass(frozen=True)
class HoldoutSplit:
    directory: Path
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    metadata: dict

    def part(self, name: str) -> np.ndarray:
        if name not in SPLIT_PARTS:
            raise ValueError(f"Unknown split part {name!r}; choose one of {SPLIT_PARTS}")
        return getattr(self, name)

    @property
    def fingerprint(self) -> str:
        """Short identity of the split used inside run fingerprints."""

        return hashlib.sha256(
            "".join(self.metadata[f"{part}_sha256"] for part in SPLIT_PARTS).encode()
        ).hexdigest()[:16]


def make_holdout_split(
    labels: np.ndarray,
    output_dir: Path,
    *,
    validation_size: float,
    test_size: float,
    seed: int,
) -> HoldoutSplit:
    if validation_size <= 0 or test_size <= 0:
        raise ValueError("validation and test fractions must be positive")
    if validation_size + test_size >= 1:
        raise ValueError("validation_size + test_size must be smaller than one")

    labels = np.asarray(labels)
    indices = np.arange(len(labels), dtype=np.int32)
    train_validation, test = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=labels
    )
    train, validation = train_test_split(
        train_validation,
        test_size=validation_size / (1.0 - test_size),
        random_state=seed + 1,
        stratify=labels[train_validation],
    )
    parts = {
        "train": train.astype(np.int32),
        "validation": validation.astype(np.int32),
        "test": test.astype(np.int32),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict = {
        "seed": seed,
        "rows": int(len(labels)),
        "classes": int(labels.max()) + 1,
        "validation_fraction": validation_size,
        "test_fraction": test_size,
    }
    for name, values in parts.items():
        np.save(output_dir / f"{name}_indices.npy", values)
        metadata[f"{name}_rows"] = int(len(values))
        metadata[f"{name}_sha256"] = indices_digest(values)
    metadata["warning"] = "Test indices are for final evaluation only; do not tune on them."
    (output_dir / "split.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return HoldoutSplit(output_dir, metadata=metadata, **parts)


def load_holdout_split(directory: Path) -> HoldoutSplit:
    metadata = json.loads((directory / "split.json").read_text(encoding="utf-8"))
    parts = {name: np.load(directory / f"{name}_indices.npy") for name in SPLIT_PARTS}
    for name, values in parts.items():
        if indices_digest(values) != metadata[f"{name}_sha256"]:
            raise ValueError(f"{name}_indices.npy does not match split.json; split was modified")
    return HoldoutSplit(directory, metadata=metadata, **parts)
