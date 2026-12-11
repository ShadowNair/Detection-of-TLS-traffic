#!/usr/bin/env python3
"""Final evaluation of the main-task pipeline on an untouched test part.

Protocol (split 90 / 5 / 5 made by ``scripts/efficiency/make_split.py``):

* train       - model fitting and the exact-lookup table;
* validation  - CNN epoch selection, CatBoost early stopping, ensemble weight;
* test        - only the numbers written by this script.

The models must have been trained with ``--split-dir`` pointing at the same split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostClassifier

from traffic_detection.data.splits import HoldoutSplit, load_holdout_split
from traffic_detection.evaluation.holdout import (
    override_report,
    paired_bootstrap_macro_f1_delta,
)
from traffic_detection.evaluation.metrics import check_class_order, confusion_matrix, f1_from_confusion
from traffic_detection.features import extract_features
from traffic_detection.lookup import PrefixHashLookup
from traffic_detection.models import build_model, config_from_checkpoint

WEIGHTS = np.linspace(0.0, 1.0, 11)


def verify_model_split(model_path: Path, split: HoldoutSplit) -> bool:
    """True if files next to the model prove it was trained on this split.

    Main-task scripts store ``val_indices.npy``; efficiency runs store the split
    fingerprint in ``run_spec.json``.  A mismatch is an error, absence is reported.
    """

    saved_validation = model_path.parent / "val_indices.npy"
    if saved_validation.exists():
        if not np.array_equal(np.load(saved_validation), split.validation):
            raise ValueError(
                f"{model_path} was trained with another validation part; retrain with --split-dir"
            )
        return True
    run_spec = model_path.parent / "run_spec.json"
    if run_spec.exists():
        recorded = json.loads(run_spec.read_text(encoding="utf-8")).get("spec", {}).get("split")
        if recorded is not None:
            if split.fingerprint not in json.dumps(recorded):
                raise ValueError(f"{model_path} was trained on another split")
            return True
    return False


def probabilities(
    cnn_model: torch.nn.Module,
    cat_model: CatBoostClassifier,
    packets: np.ndarray,
    device: torch.device,
    cnn_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    cat_prob = np.asarray(cat_model.predict_proba(extract_features(packets)), dtype=np.float32)
    cnn_prob = np.empty_like(cat_prob)
    with torch.inference_mode():
        for start in range(0, len(packets), cnn_batch_size):
            stop = min(start + cnn_batch_size, len(packets))
            x = torch.as_tensor(packets[start:stop], device=device)
            cnn_prob[start:stop] = torch.softmax(cnn_model(x), dim=1).cpu().numpy()
    return cnn_prob, cat_prob


def blend_grid(
    cnn_model: torch.nn.Module,
    cat_model: CatBoostClassifier,
    packets: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    n_classes: int,
    device: torch.device,
    args: argparse.Namespace,
    *,
    description: str,
) -> tuple[list[dict[str, float]], np.ndarray, np.ndarray]:
    """Metrics for every weight plus targets and per-weight predictions (rows in ``indices`` order)."""

    matrices = [np.zeros((n_classes, n_classes), dtype=np.int64) for _ in WEIGHTS]
    target = np.empty(len(indices), dtype=np.int64)
    predictions = np.empty((len(WEIGHTS), len(indices)), dtype=np.int16)
    for start in range(0, len(indices), args.chunk_size):
        stop = min(start + args.chunk_size, len(indices))
        batch = indices[start:stop]
        block = np.asarray(packets[batch], dtype=np.int16)
        cnn_prob, cat_prob = probabilities(cnn_model, cat_model, block, device, args.cnn_batch_size)
        target[start:stop] = np.asarray(labels[batch], dtype=np.int64)
        for position, weight in enumerate(WEIGHTS):
            prediction = np.argmax(weight * cnn_prob + (1.0 - weight) * cat_prob, axis=1)
            predictions[position, start:stop] = prediction
            matrices[position] += confusion_matrix(target[start:stop], prediction, n_classes)
        print(f"{description}: {stop:,}/{len(indices):,}", flush=True)
    grid = []
    for weight, matrix in zip(WEIGHTS, matrices):
        metrics = f1_from_confusion(matrix)
        grid.append(
            {
                "cnn_weight": float(weight),
                "macro_f1": float(metrics["macro_f1"]),
                "weighted_f1": float(metrics["weighted_f1"]),
                "accuracy": float(metrics["accuracy"]),
            }
        )
    return grid, target, predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--cnn-checkpoint", type=Path, required=True)
    parser.add_argument("--catboost-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=25_000)
    parser.add_argument("--cnn-batch-size", type=int, default=8192)
    parser.add_argument(
        "--bootstrap", type=int, default=1000, help="resamples for 95%% intervals; 0 disables"
    )
    parser.add_argument("--lookup-min-support", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    split = load_holdout_split(args.split_dir)
    packets = np.load(args.data_dir / "train_packets.npy", mmap_mode="r")
    labels = np.load(args.data_dir / "train_labels.npy", mmap_mode="r")
    n_classes = len(json.loads((args.data_dir / "classes.json").read_text(encoding="utf-8")))

    verified = {
        "cnn": verify_model_split(args.cnn_checkpoint, split),
        "catboost": verify_model_split(args.catboost_model, split),
    }
    for name, ok in verified.items():
        if not ok:
            print(f"WARNING: no record that the {name} model was trained on this split")

    cat_model = CatBoostClassifier()
    cat_model.load_model(args.catboost_model)
    check_class_order(cat_model.classes_, n_classes, "CatBoost")
    checkpoint = torch.load(args.cnn_checkpoint, map_location="cpu", weights_only=True)
    cnn_model = build_model(config_from_checkpoint(checkpoint))
    cnn_model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_model.to(device).eval()

    # 1. Ensemble weight: validation only.
    validation = np.sort(split.validation)
    validation_grid, _, _ = blend_grid(
        cnn_model, cat_model, packets, labels, validation, n_classes, device, args, description="validation"
    )
    best_position = max(range(len(WEIGHTS)), key=lambda position: validation_grid[position]["macro_f1"])
    best_weight = float(WEIGHTS[best_position])

    # 2. Final numbers: test only, with the weight fixed above.
    test = np.sort(split.test)
    test_grid, target, predictions = blend_grid(
        cnn_model, cat_model, packets, labels, test, n_classes, device, args, description="test"
    )
    cnn_prediction, ensemble_prediction = predictions[-1], predictions[best_position]
    bootstrap = {"n_resamples": args.bootstrap, "seed": args.seed}
    test_report = {
        "rows": int(len(test)),
        "catboost": test_grid[0],
        "cnn": test_grid[-1],
        "ensemble": test_grid[best_position],
        "ensemble_minus_cnn_macro_f1": paired_bootstrap_macro_f1_delta(
            target, ensemble_prediction, cnn_prediction, n_classes, **bootstrap
        ),
        "grid": test_grid,
    }

    # 3. Exact lookup: table from train rows only, applied to test.
    train = np.sort(split.train)
    train_packets = np.asarray(packets[train], dtype=np.int16)
    train_labels = np.asarray(labels[train], dtype=np.int32)
    test_packets = np.asarray(packets[test], dtype=np.int16)
    lookup_report = []
    for min_support in args.lookup_min_support:
        lookup = PrefixHashLookup(prefix_lengths=(packets.shape[1],), min_support=min_support, min_purity=1.0)
        lookup.fit(train_packets, train_labels)
        lookup_prediction = lookup.predict(test_packets, default_label=-1)
        row: dict = {
            "min_support": int(min_support),
            "train_rows": int(len(train)),
            "table_rows": int(lookup.tables_[0].keys.size),
        }
        for name, base in (("ensemble", ensemble_prediction), ("cnn", cnn_prediction)):
            row[name] = override_report(target, base, lookup_prediction, n_classes)
        if row["ensemble"]["covered_rows"]:
            combined = np.where(lookup_prediction >= 0, lookup_prediction, ensemble_prediction)
            row["ensemble_with_lookup_minus_ensemble_macro_f1"] = paired_bootstrap_macro_f1_delta(
                target, combined, ensemble_prediction, n_classes, **bootstrap
            )
        lookup_report.append(row)
        print(
            f"lookup min_support={min_support}: {row['ensemble']['covered_rows']:,} test rows covered",
            flush=True,
        )

    payload = {
        "protocol": {
            "split": {key: split.metadata[key] for key in split.metadata if key != "warning"},
            "split_fingerprint": split.fingerprint,
            "weight_selected_on": "validation",
            "metrics_reported_on": "test",
            "lookup_table_built_from": "train",
            "models_trained_on_this_split": verified,
        },
        "models": {"cnn_checkpoint": args.cnn_checkpoint.name, "catboost_model": args.catboost_model.name},
        "validation": {"rows": int(len(validation)), "best_cnn_weight": best_weight, "grid": validation_grid},
        "test": test_report,
        "lookup": lookup_report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== test, weight chosen on validation ===")
    for name in ("catboost", "cnn", "ensemble"):
        metrics = test_report[name]
        print(f"{name:9s} macro-F1 {metrics['macro_f1']:.5f}  accuracy {metrics['accuracy']:.5f}")
    delta = test_report["ensemble_minus_cnn_macro_f1"]
    interval = f" [{delta['ci95_low']:+.5f}; {delta['ci95_high']:+.5f}]" if "ci95_low" in delta else ""
    print(f"CNN weight {best_weight:.1f}; ensemble - CNN: {delta['delta']:+.5f}{interval}")
    for row in lookup_report:
        report = row["ensemble"]
        if not report["covered_rows"]:
            print(f"lookup min_support={row['min_support']}: no test row repeats a train row")
            continue
        print(
            f"lookup min_support={row['min_support']}: coverage {report['coverage']:.2%}, "
            f"lookup accuracy {report['lookup_accuracy_on_covered']:.4f} vs ensemble "
            f"{report['model_accuracy_on_covered']:.4f} on the same rows, "
            f"fixed {report['fixed_rows']:,} / broken {report['broken_rows']:,}, "
            f"macro-F1 {report['macro_f1_delta']:+.5f}"
        )
    print("saved:", args.output)


if __name__ == "__main__":
    main()
