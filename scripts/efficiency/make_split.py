#!/usr/bin/env python3
"""Create (or verify) the train/validation/test split shared by all efficiency experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from traffic_detection.data.splits import load_holdout_split, make_holdout_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-size", type=float, default=0.05)
    parser.add_argument("--test-size", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--expect-split-json",
        type=Path,
        help="split.json of an earlier run; the new split must have identical hashes",
    )
    args = parser.parse_args()

    if (args.output_dir / "split.json").exists():
        split = load_holdout_split(args.output_dir)
        print("Existing split verified:", args.output_dir)
    else:
        labels = np.load(args.data_dir / "train_labels.npy", mmap_mode="r")
        split = make_holdout_split(
            labels,
            args.output_dir,
            validation_size=args.validation_size,
            test_size=args.test_size,
            seed=args.seed,
        )
    if args.expect_split_json:
        expected = json.loads(args.expect_split_json.read_text(encoding="utf-8"))
        for part in ("train", "validation", "test"):
            if expected[f"{part}_sha256"] != split.metadata[f"{part}_sha256"]:
                raise SystemExit(f"{part} indices differ from {args.expect_split_json}")
        print("Split is identical to", args.expect_split_json)
    print(json.dumps(split.metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
