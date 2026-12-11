#!/usr/bin/env python3
"""Download and unpack the competition data with the Kaggle CLI.

Requires ``pip install kaggle`` and Kaggle API credentials: either
``~/.kaggle/kaggle.json`` or the ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` environment
variables, and the competition rules accepted on its Kaggle page.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

COMPETITION = "whos-talking-classify-encrypted-tcp-traffic-spring-2"
REQUIRED = ("train.csv", "test.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--competition", default=COMPETITION)
    args = parser.parse_args()

    if all((args.output_dir / name).is_file() for name in REQUIRED):
        print("Data already present in", args.output_dir)
        return
    if shutil.which("kaggle") is None:
        raise SystemExit("Kaggle CLI not found: pip install kaggle")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", args.competition, "-p", str(args.output_dir)],
        check=True,
    )
    for archive in args.output_dir.glob("*.zip"):
        with zipfile.ZipFile(archive) as source:
            source.extractall(args.output_dir)
        archive.unlink()
    missing = [name for name in REQUIRED if not (args.output_dir / name).is_file()]
    if missing:
        raise SystemExit(f"Archive did not contain {missing}; check the competition files")
    print("Data ready in", args.output_dir)


if __name__ == "__main__":
    main()
