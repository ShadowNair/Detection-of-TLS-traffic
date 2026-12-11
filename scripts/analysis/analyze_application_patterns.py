#!/usr/bin/env python3
"""Build reproducible per-application traffic profiles and visual diagnostics.

The script never reads the full competition dataset into RAM.  It can consume
either the original ``train.csv`` in chunks or the prepared NumPy memmaps made
by ``prepare_data.py``.  All reported values are descriptive statistics; no
model is trained here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from traffic_detection.analysis.application_profiles import (
    FEATURE_LABELS_RU,
    N_PACKETS,
    PROFILE_FEATURES,
    add_clusters,
    build_cluster_summary,
    build_nearest_neighbors,
    build_profile_frame,
    collect_profiles,
    iter_csv_batches,
    iter_prepared_batches,
    selected_labels,
)

COLORS = ["#275D8C", "#D17A22", "#37805B", "#B84A4A", "#7656A8", "#2A8C9D"]


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_class_balance(profiles: pd.DataFrame, output_dir: Path) -> None:
    ordered = profiles.sort_values("flows", ascending=False).reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(8.8, 4.8))
    x = np.arange(1, len(ordered) + 1)
    axis.plot(x, ordered["flows"], color=COLORS[0], linewidth=1.8)
    axis.fill_between(x, ordered["flows"], color=COLORS[0], alpha=0.12)
    axis.set_yscale("log")
    axis.set_title("Число обучающих потоков по классам")
    axis.set_xlabel("Класс после сортировки по убыванию")
    axis.set_ylabel("Число потоков (логарифмическая шкала)")
    save_figure(figure, output_dir / "class_frequency_all.png")

    top = ordered.head(20).sort_values("flows")
    figure, axis = plt.subplots(figsize=(8.8, 6.2))
    axis.barh(top["app_service"], top["flows"], color=COLORS[0])
    axis.set_title("Двадцать крупнейших классов")
    axis.set_xlabel("Число потоков")
    axis.grid(axis="x", alpha=0.2)
    axis.grid(axis="y", visible=False)
    save_figure(figure, output_dir / "class_frequency_top20.png")


def plot_behavior_scatter(profiles: pd.DataFrame, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.0, 6.0))
    sizes = 18 + 95 * np.sqrt(profiles["flows"] / profiles["flows"].max())
    points = axis.scatter(
        profiles["mean_flow_length"],
        profiles["large_packet_share"] * 100,
        c=(1 - profiles["client_byte_share"]) * 100,
        s=sizes,
        cmap="viridis",
        alpha=0.74,
        linewidths=0.25,
        edgecolors="white",
    )
    candidates = pd.concat(
        [
            profiles.nlargest(3, "mean_flow_length"),
            profiles.nsmallest(3, "mean_flow_length"),
            profiles.nlargest(3, "large_packet_share"),
            profiles.nsmallest(3, "large_packet_share"),
        ]
    ).drop_duplicates("app_service")
    for _, row in candidates.iterrows():
        axis.annotate(
            str(row["app_service"]),
            (row["mean_flow_length"], row["large_packet_share"] * 100),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
        )
    axis.set_title("Поведенческие профили приложений")
    axis.set_xlabel("Среднее число пакетов в усеченном потоке")
    axis.set_ylabel("Доля крупных пакетов ≥1200 Б, %")
    colorbar = figure.colorbar(points, ax=axis, pad=0.02)
    colorbar.set_label("Доля байтов от сервера, %")
    save_figure(figure, output_dir / "application_behavior_scatter.png")


def plot_feature_heatmap(profiles: pd.DataFrame, output_dir: Path) -> None:
    labels = selected_labels(profiles)
    selected = profiles.set_index("app_service").loc[labels, PROFILE_FEATURES]
    standardized = (selected - profiles[PROFILE_FEATURES].mean()) / profiles[PROFILE_FEATURES].std(ddof=0)
    figure, axis = plt.subplots(figsize=(11.2, 6.0))
    image = axis.imshow(standardized, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    axis.set_yticks(np.arange(len(labels)), labels=labels)
    axis.set_xticks(
        np.arange(len(PROFILE_FEATURES)),
        labels=[FEATURE_LABELS_RU[name] for name in PROFILE_FEATURES],
        rotation=35,
        ha="right",
    )
    axis.set_title("Профили выбранных приложений относительно среднего по классам")
    axis.grid(False)
    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Стандартизованное отклонение (z-score)")
    save_figure(figure, output_dir / "selected_application_heatmap.png")


def plot_position_profiles(
    profiles: pd.DataFrame, position_profiles: dict[str, np.ndarray], output_dir: Path
) -> None:
    labels = selected_labels(profiles, maximum=8)
    positions = np.arange(1, N_PACKETS + 1)

    figure, axis = plt.subplots(figsize=(9.4, 5.4))
    for index, label in enumerate(labels):
        axis.plot(
            positions,
            position_profiles[label][2],
            label=label,
            color=COLORS[index % len(COLORS)],
            linewidth=1.7,
            alpha=0.9,
        )
    axis.set_title("Средний абсолютный размер пакета по позиции")
    axis.set_xlabel("Позиция пакета в потоке")
    axis.set_ylabel("Размер, байт (среди непустых позиций)")
    axis.set_xticks(np.arange(1, N_PACKETS + 1, 2))
    axis.legend(ncol=2, frameon=False, fontsize=8)
    save_figure(figure, output_dir / "packet_position_size_profiles.png")

    direction_matrix = np.vstack([2 * position_profiles[label][1] - 1 for label in labels])
    occupancy = np.vstack([position_profiles[label][0] for label in labels])
    direction_matrix = np.where(occupancy > 0, direction_matrix, np.nan)
    figure, axis = plt.subplots(figsize=(11.0, 4.7))
    image = axis.imshow(direction_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axis.set_yticks(np.arange(len(labels)), labels=labels)
    axis.set_xticks(np.arange(N_PACKETS), labels=np.arange(1, N_PACKETS + 1))
    axis.set_title("Преобладающее направление пакетов по позиции")
    axis.set_xlabel("Позиция пакета в потоке")
    axis.grid(False)
    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_ticks([-1, 0, 1], labels=["сервер", "баланс", "клиент"])
    save_figure(figure, output_dir / "packet_position_direction_heatmap.png")


def plot_clusters(profiles: pd.DataFrame, centers: np.ndarray, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.0, 6.0))
    for cluster in sorted(profiles["cluster"].unique()):
        subset = profiles[profiles["cluster"] == cluster]
        axis.scatter(
            subset["pca_1"],
            subset["pca_2"],
            s=35,
            alpha=0.72,
            label=f"Кластер {cluster}",
            color=COLORS[int(cluster) % len(COLORS)],
        )
    for label in selected_labels(profiles, maximum=10):
        row = profiles[profiles["app_service"] == label].iloc[0]
        axis.annotate(
            label, (row["pca_1"], row["pca_2"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5
        )
    axis.set_title("Кластеры приложений по агрегированным характеристикам")
    axis.set_xlabel("PCA-компонента 1")
    axis.set_ylabel("PCA-компонента 2")
    axis.legend(frameon=False, ncol=2)
    save_figure(figure, output_dir / "application_clusters_pca.png")

    figure, axis = plt.subplots(figsize=(11.2, 4.6))
    image = axis.imshow(centers, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
    axis.set_yticks(np.arange(len(centers)), labels=[f"Кластер {i}" for i in range(len(centers))])
    axis.set_xticks(
        np.arange(len(PROFILE_FEATURES)),
        labels=[FEATURE_LABELS_RU[name] for name in PROFILE_FEATURES],
        rotation=35,
        ha="right",
    )
    axis.set_title("Средние стандартизованные признаки кластеров")
    axis.grid(False)
    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("z-score центра кластера")
    save_figure(figure, output_dir / "cluster_feature_heatmap.png")


def build_findings(profiles: pd.DataFrame, cluster_summary: pd.DataFrame) -> dict[str, object]:
    extremes: dict[str, object] = {}
    for feature in PROFILE_FEATURES:
        columns = ["app_service", feature]
        extremes[feature] = {
            "highest": profiles.nlargest(5, feature)[columns].to_dict("records"),
            "lowest": profiles.nsmallest(5, feature)[columns].to_dict("records"),
        }
    correlations = profiles[PROFILE_FEATURES].corr()
    pairs: list[dict[str, object]] = []
    for left_index, left in enumerate(PROFILE_FEATURES):
        for right in PROFILE_FEATURES[left_index + 1 :]:
            pairs.append(
                {
                    "feature_1": left,
                    "feature_2": right,
                    "correlation": float(correlations.loc[left, right]),
                }
            )
    strongest = sorted(pairs, key=lambda row: abs(float(row["correlation"])), reverse=True)[:10]
    return {
        "applications": int(len(profiles)),
        "flows": int(profiles["flows"].sum()),
        "profile_features": PROFILE_FEATURES,
        "strongest_profile_correlations": strongest,
        "extremes": extremes,
        "clusters": cluster_summary.to_dict("records"),
        "method_note": (
            "Кластеры построены по стандартизованным средним профилям классов. "
            "Они являются описательным инструментом и не используются как истинные метки."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-csv", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=200_000)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_plots()

    if args.train_csv is not None:
        batches = iter_csv_batches(args.train_csv, args.batch_size)
        total_rows = None
    else:
        packet_path = args.data_dir / "train_packets.npy"
        total_rows = len(np.load(packet_path, mmap_mode="r"))
        batches = iter_prepared_batches(args.data_dir, args.batch_size)

    accumulators = collect_profiles(batches, total_rows=total_rows)
    profiles, position_profiles = build_profile_frame(accumulators)
    standardized, centers = add_clusters(profiles, args.clusters, args.seed)
    cluster_summary = build_cluster_summary(profiles, standardized, centers)
    neighbors = build_nearest_neighbors(profiles, standardized)

    profiles.to_csv(args.output_dir / "application_profiles.csv", index=False)
    cluster_summary.to_csv(args.output_dir / "cluster_summary.csv", index=False)
    neighbors.to_csv(args.output_dir / "nearest_applications.csv", index=False)
    profiles.set_index("app_service").loc[
        selected_labels(profiles),
        ["flows", *PROFILE_FEATURES, "first_packet_client_share", "cluster"],
    ].reset_index().to_csv(args.output_dir / "selected_application_profiles.csv", index=False)
    np.savez_compressed(
        args.output_dir / "position_profiles.npz",
        labels=np.asarray(sorted(position_profiles), dtype=str),
        profiles=np.stack([position_profiles[label] for label in sorted(position_profiles)]),
    )

    plot_class_balance(profiles, args.output_dir)
    plot_behavior_scatter(profiles, args.output_dir)
    plot_feature_heatmap(profiles, args.output_dir)
    plot_position_profiles(profiles, position_profiles, args.output_dir)
    plot_clusters(profiles, centers, args.output_dir)
    findings = build_findings(profiles, cluster_summary)
    (args.output_dir / "pattern_findings.json").write_text(
        json.dumps(findings, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved application analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
