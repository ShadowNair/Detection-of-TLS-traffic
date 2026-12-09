#!/usr/bin/env python3
"""Create one immutable train/validation/test split for all experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int32).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-size", type=float, default=0.05)
    parser.add_argument("--test-size", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.validation_size <= 0 or args.test_size <= 0:
        raise ValueError("validation and test fractions must be positive")
    if args.validation_size + args.test_size >= 1:
        raise ValueError("validation-size + test-size must be smaller than one")

    labels = np.load(args.data_dir / "train_labels.npy", mmap_mode="r")
    indices = np.arange(len(labels), dtype=np.int32)
    train_val, test = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=np.asarray(labels),
    )
    relative_validation = args.validation_size / (1.0 - args.test_size)
    train, validation = train_test_split(
        train_val,
        test_size=relative_validation,
        random_state=args.seed + 1,
        stratify=np.asarray(labels)[train_val],
    )
    train = train.astype(np.int32, copy=False)
    validation = validation.astype(np.int32, copy=False)
    test = test.astype(np.int32, copy=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "train_indices.npy", train)
    np.save(args.output_dir / "validation_indices.npy", validation)
    np.save(args.output_dir / "test_indices.npy", test)
    metadata = {
        "seed": args.seed,
        "rows": int(len(labels)),
        "classes": int(np.max(labels)) + 1,
        "validation_fraction": args.validation_size,
        "test_fraction": args.test_size,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "train_sha256": digest(train),
        "validation_sha256": digest(validation),
        "test_sha256": digest(test),
        "warning": "Test indices are for final evaluation only; do not tune on them.",
    }
    (args.output_dir / "split.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
