"""Classical-ML candidate: CatBoost on 30 raw sizes + 33 flow aggregates.

CatBoost builds *oblivious* trees (one split per depth level), so prediction
for one flow is ``depth`` comparisons per tree plus adding a leaf vector of 252
class scores.  This makes it a strong candidate for low batch-1 latency; the
price is model size: ``iterations * 2**depth * n_classes`` leaf values.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..data.csv_memmap import iter_batches
from ..data.sampling import balanced_sample_indices
from ..data.splits import load_holdout_split
from ..evaluation.metrics import confusion_matrix, f1_from_confusion
from ..experiments.run_registry import RunState, file_sha256, prepare_run_directory, read_fingerprint
from ..features import extract_features


@dataclass(frozen=True)
class CatBoostConfig:
    depth: int = 6
    learning_rate: float = 0.15
    max_iterations: int = 1000
    early_stopping_rounds: int = 50
    l2_leaf_reg: float = 4.0
    border_count: int = 64
    cap_per_class: int = 5000
    validation_rows: int = 100_000
    task_type: str = "GPU"
    seed: int = 42


def _features(packets: np.ndarray, indices: np.ndarray, batch_size: int = 200_000) -> np.ndarray:
    ordered = np.sort(indices)
    result = np.empty((len(ordered), 63), dtype=np.float32)
    for start, stop, batch in iter_batches(ordered, batch_size):
        result[start:stop] = extract_features(np.asarray(packets[batch], dtype=np.int16))
    # Restore the caller's order.
    return result[np.argsort(np.argsort(indices))]


def _metrics(target: np.ndarray, prediction: np.ndarray, n_classes: int) -> dict[str, float]:
    values = f1_from_confusion(confusion_matrix(target, prediction, n_classes))
    return {key: float(values[key]) for key in ("macro_f1", "weighted_f1", "accuracy")}


def run_catboost(
    *,
    data_dir: Path,
    split_dir: Path,
    output_dir: Path,
    run_name: str,
    config: CatBoostConfig,
    overwrite: bool = False,
) -> dict[str, Any]:
    from catboost import CatBoostClassifier

    split = load_holdout_split(split_dir)
    labels = np.load(data_dir / "train_labels.npy", mmap_mode="r")
    packets = np.load(data_dir / "train_packets.npy", mmap_mode="r")
    n_classes = len(json.loads((data_dir / "classes.json").read_text(encoding="utf-8")))
    spec = {
        "run_name": run_name,
        "family": "catboost",
        "catboost": asdict(config),
        "split": split.fingerprint,
        "data": {"rows": int(len(labels)), "classes": n_classes},
    }
    state = prepare_run_directory(output_dir, spec, overwrite=overwrite)
    if state is RunState.COMPLETE:
        print(f"[{run_name}] reusing finished run with identical specification")
        return json.loads((output_dir / "experiment.json").read_text(encoding="utf-8"))

    y = np.asarray(labels)
    train = split.train[balanced_sample_indices(y[split.train], config.cap_per_class, config.seed)]
    rng = np.random.default_rng(config.seed)
    early_stop = split.validation
    if 0 < config.validation_rows < len(early_stop):
        early_stop = rng.choice(early_stop, size=config.validation_rows, replace=False)

    model = CatBoostClassifier(
        loss_function="MultiClass",
        depth=config.depth,
        learning_rate=config.learning_rate,
        iterations=config.max_iterations,
        l2_leaf_reg=config.l2_leaf_reg,
        border_count=config.border_count,
        od_type="Iter",
        od_wait=config.early_stopping_rounds,
        random_seed=config.seed,
        task_type=config.task_type,
        verbose=50,
        allow_writing_files=False,
    )
    started = time.perf_counter()
    model.fit(
        _features(packets, train),
        y[train],
        eval_set=(_features(packets, early_stop), y[early_stop]),
        use_best_model=True,
    )
    training_seconds = time.perf_counter() - started  # includes feature extraction
    histories = [values for part in model.get_evals_result().values() for values in part.values()]
    iterations_run = max((len(values) for values in histories), default=int(model.tree_count_))
    model_path = output_dir / "model.cbm"
    model.save_model(str(model_path))

    def evaluate(indices: np.ndarray) -> dict[str, float]:
        prediction = np.asarray(model.predict(_features(packets, indices))).reshape(-1).astype(np.int64)
        return _metrics(y[indices], prediction, n_classes)

    experiment = {
        "status": "complete",
        "run_name": run_name,
        "family": "catboost",
        "fingerprint": read_fingerprint(output_dir),
        "catboost_config": asdict(config),
        "split": split.fingerprint,
        "train_rows": int(len(train)),
        "trees": int(model.tree_count_),
        "best_iteration": int(model.get_best_iteration()),
        "iterations_run": iterations_run,
        # ``tree_count_`` is cut to the best iteration by ``use_best_model``, so it cannot
        # tell whether early stopping fired; the length of the evaluation history can.
        "converged": iterations_run < config.max_iterations,
        "training_seconds": training_seconds,
        "checkpoint_bytes": model_path.stat().st_size,
        "checkpoint_sha256": file_sha256(model_path),
        "best_validation": evaluate(split.validation),
        "test": evaluate(split.test),
    }
    (output_dir / "experiment.json").write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return experiment
