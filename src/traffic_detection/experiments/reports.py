"""Tables and figures that summarise groups of finished runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_experiment(run_dir: Path) -> dict:
    return json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))


def training_table(run_dirs: list[Path]) -> pd.DataFrame:
    """How each run was trained and whether early stopping ended it."""

    rows = []
    for run_dir in run_dirs:
        experiment = load_experiment(run_dir)
        training = experiment.get("training_config", {})
        rows.append(
            {
                "run": experiment["run_name"],
                "parameters": experiment.get("parameter_count"),
                "macs_per_flow": experiment.get("macs_per_flow"),
                "receptive_field": experiment.get("receptive_field"),
                "schedule": training.get("schedule"),
                "learning_rate": training.get("learning_rate"),
                "epochs_trained": experiment.get("epochs_trained"),
                "best_epoch": experiment.get("best_epoch"),
                "stop_reason": experiment.get("stop_reason"),
                "converged": experiment.get("converged"),
                "val_macro_f1": experiment["best_validation"]["macro_f1"],
                "test_macro_f1": experiment.get("test", {}).get("macro_f1"),
                "minutes": experiment.get("training_seconds", 0.0) / 60.0,
            }
        )
    return pd.DataFrame(rows)


def short_flow_f1(run_dir: Path, part: str = "validation") -> float | None:
    path = run_dir / f"errors_{part}" / "error_slices.csv"
    if not path.exists():
        return None
    slices = pd.read_csv(path)
    selected = slices[(slices.slice == "flow_length") & (slices.group == "1-5")]
    return float(selected.macro_f1.iloc[0]) if len(selected) else None


def ablation_table(run_dirs: list[Path], reference: str, changes: dict[str, str]) -> pd.DataFrame:
    """Validation macro-F1 of one-factor variants relative to the reference run.

    ``changes`` maps run name -> human-readable description of the single change.
    """

    table = training_table(run_dirs)
    table["change"] = table.run.map(changes).fillna("")
    table["short_flow_f1"] = [short_flow_f1(path) for path in run_dirs]
    ref = table.loc[table.run == reference].iloc[0]
    table["delta_val_macro_f1"] = table.val_macro_f1 - ref.val_macro_f1
    if table.short_flow_f1.notna().all():
        table["delta_short_flow_f1"] = table.short_flow_f1 - ref.short_flow_f1
    return table[
        [
            c
            for c in (
                "run",
                "change",
                "parameters",
                "receptive_field",
                "val_macro_f1",
                "delta_val_macro_f1",
                "short_flow_f1",
                "delta_short_flow_f1",
                "best_epoch",
            )
            if c in table.columns
        ]
    ]


def plot_learning_curves(run_dirs: list[Path], path: Path, title: str) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    for run_dir in run_dirs:
        experiment = load_experiment(run_dir)
        history = pd.DataFrame(experiment["history"])
        label = experiment["run_name"]
        left.plot(history.epoch, history.macro_f1, marker="o", markersize=3, label=label)
        if "learning_rate_end" in history:
            right.plot(history.epoch, history.learning_rate_end, marker="o", markersize=3, label=label)
    left.set(xlabel="Эпоха", ylabel="Validation macro-F1", title="Качество по эпохам")
    right.set(xlabel="Эпоха", ylabel="LR в конце эпохи", title="Learning rate", yscale="log")
    for axis in (left, right):
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
