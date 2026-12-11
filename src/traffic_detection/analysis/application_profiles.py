"""Per-application behaviour profiles aggregated over the whole training set.

Statistics are accumulated in streaming batches, so the 8 million flows never
have to fit in memory at once.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

N_PACKETS = 30
PROFILE_FEATURES = [
    "mean_flow_length",
    "full_length_share",
    "client_packet_share",
    "client_byte_share",
    "mean_abs_packet_size",
    "mean_direction_changes",
    "small_packet_share",
    "large_packet_share",
    "near_mtu_packet_share",
]
FEATURE_LABELS_RU = {
    "mean_flow_length": "средняя длина потока",
    "full_length_share": "доля потоков длины 30",
    "client_packet_share": "доля пакетов клиента",
    "client_byte_share": "доля байтов клиента",
    "mean_abs_packet_size": "средний размер пакета",
    "mean_direction_changes": "смены направления",
    "small_packet_share": "доля пакетов ≤64 Б",
    "large_packet_share": "доля пакетов ≥1200 Б",
    "near_mtu_packet_share": "доля пакетов ≥1400 Б",
}
PREFERRED_LABELS = [
    "Telegram",
    "WhatsApp",
    "YouTube",
    "yandex_video",
    "Twitch",
    "Spotify",
    "zoom",
    "Teams",
    "google_drive",
    "DoH_DoT",
    "Instagram",
    "GMail",
]


@dataclass
class ClassAccumulator:
    flows: int = 0
    packets: int = 0
    client_packets: int = 0
    server_packets: int = 0
    abs_bytes: int = 0
    client_bytes: int = 0
    server_bytes: int = 0
    direction_changes: int = 0
    small_packets: int = 0
    medium_packets: int = 0
    large_packets: int = 0
    near_mtu_packets: int = 0
    first_packet_client: int = 0
    first_packet_abs_sum: int = 0
    prefix_5_abs_sum: int = 0
    flow_length_hist: np.ndarray = field(default_factory=lambda: np.zeros(N_PACKETS + 1, dtype=np.int64))
    position_nonzero: np.ndarray = field(default_factory=lambda: np.zeros(N_PACKETS, dtype=np.int64))
    position_positive: np.ndarray = field(default_factory=lambda: np.zeros(N_PACKETS, dtype=np.int64))
    position_abs_sum: np.ndarray = field(default_factory=lambda: np.zeros(N_PACKETS, dtype=np.int64))


def _safe_divide(numerator: float | np.ndarray, denominator: float | np.ndarray):
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(np.asarray(numerator), dtype=np.float64),
        where=np.asarray(denominator) != 0,
    )


def _histogram_median(histogram: np.ndarray) -> int:
    total = int(histogram.sum())
    if total == 0:
        return 0
    return int(np.searchsorted(np.cumsum(histogram), (total + 1) // 2))


def iter_csv_batches(path: Path, chunk_size: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for chunk in pd.read_csv(path, chunksize=chunk_size, dtype={"app_service": "string"}):
        labels = chunk.iloc[:, 0].astype(str).to_numpy()
        packets = chunk.iloc[:, 1 : N_PACKETS + 1].fillna(0).to_numpy(dtype=np.int16, copy=False)
        yield labels, packets


def iter_prepared_batches(data_dir: Path, batch_size: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    packets = np.load(data_dir / "train_packets.npy", mmap_mode="r")
    encoded = np.load(data_dir / "train_labels.npy", mmap_mode="r")
    classes = np.asarray(json.loads((data_dir / "classes.json").read_text(encoding="utf-8")), dtype=object)
    for start in range(0, len(packets), batch_size):
        stop = min(start + batch_size, len(packets))
        yield (
            classes[np.asarray(encoded[start:stop], dtype=np.int64)],
            np.asarray(packets[start:stop], dtype=np.int16),
        )


def update_accumulators(
    accumulators: dict[str, ClassAccumulator], labels: np.ndarray, packets: np.ndarray
) -> None:
    values = packets.astype(np.int32, copy=False)
    absolute = np.abs(values)
    valid = values != 0
    positive = values > 0
    negative = values < 0
    lengths = valid.sum(axis=1)
    adjacent_valid = valid[:, :-1] & valid[:, 1:]
    direction_changes = ((np.sign(values[:, :-1]) != np.sign(values[:, 1:])) & adjacent_valid).sum(axis=1)

    unique_labels, inverse = np.unique(labels.astype(str), return_inverse=True)
    for local_index, label in enumerate(unique_labels):
        mask = inverse == local_index
        rows = values[mask]
        row_abs = absolute[mask]
        row_valid = valid[mask]
        row_positive = positive[mask]
        row_negative = negative[mask]
        row_lengths = lengths[mask]
        accumulator = accumulators[str(label)]

        accumulator.flows += int(mask.sum())
        accumulator.packets += int(row_valid.sum())
        accumulator.client_packets += int(row_positive.sum())
        accumulator.server_packets += int(row_negative.sum())
        accumulator.abs_bytes += int(row_abs.sum(dtype=np.int64))
        accumulator.client_bytes += int(np.where(row_positive, rows, 0).sum(dtype=np.int64))
        accumulator.server_bytes += int(np.where(row_negative, -rows, 0).sum(dtype=np.int64))
        accumulator.direction_changes += int(direction_changes[mask].sum())
        accumulator.small_packets += int(((row_abs > 0) & (row_abs <= 64)).sum())
        accumulator.medium_packets += int(((row_abs >= 65) & (row_abs < 1200)).sum())
        accumulator.large_packets += int((row_abs >= 1200).sum())
        accumulator.near_mtu_packets += int((row_abs >= 1400).sum())
        accumulator.first_packet_client += int((rows[:, 0] > 0).sum())
        accumulator.first_packet_abs_sum += int(row_abs[:, 0].sum(dtype=np.int64))
        accumulator.prefix_5_abs_sum += int(row_abs[:, :5].sum(dtype=np.int64))
        accumulator.flow_length_hist += np.bincount(row_lengths, minlength=N_PACKETS + 1)[: N_PACKETS + 1]
        accumulator.position_nonzero += row_valid.sum(axis=0, dtype=np.int64)
        accumulator.position_positive += row_positive.sum(axis=0, dtype=np.int64)
        accumulator.position_abs_sum += row_abs.sum(axis=0, dtype=np.int64)


def collect_profiles(
    batches: Iterable[tuple[np.ndarray, np.ndarray]], total_rows: int | None = None
) -> dict[str, ClassAccumulator]:
    accumulators: dict[str, ClassAccumulator] = defaultdict(ClassAccumulator)
    processed = 0
    for labels, packets in batches:
        update_accumulators(accumulators, labels, packets)
        processed += len(labels)
        suffix = f"/{total_rows:,}" if total_rows is not None else ""
        print(f"application analysis: {processed:,}{suffix}", flush=True)
    return dict(accumulators)


def build_profile_frame(
    accumulators: dict[str, ClassAccumulator],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows: list[dict[str, object]] = []
    position_profiles: dict[str, np.ndarray] = {}
    for label, item in sorted(accumulators.items()):
        total_bytes = item.client_bytes + item.server_bytes
        rows.append(
            {
                "app_service": label,
                "flows": item.flows,
                "packets": item.packets,
                "mean_flow_length": item.packets / item.flows,
                "median_flow_length": _histogram_median(item.flow_length_hist),
                "full_length_share": item.flow_length_hist[N_PACKETS] / item.flows,
                "client_packet_share": item.client_packets / item.packets,
                "client_byte_share": item.client_bytes / total_bytes,
                "mean_abs_packet_size": item.abs_bytes / item.packets,
                "mean_direction_changes": item.direction_changes / item.flows,
                "small_packet_share": item.small_packets / item.packets,
                "medium_packet_share": item.medium_packets / item.packets,
                "large_packet_share": item.large_packets / item.packets,
                "near_mtu_packet_share": item.near_mtu_packets / item.packets,
                "first_packet_client_share": item.first_packet_client / item.flows,
                "mean_first_packet_size": item.first_packet_abs_sum / item.flows,
                "mean_prefix_5_bytes": item.prefix_5_abs_sum / item.flows,
            }
        )
        position_profiles[label] = np.vstack(
            (
                _safe_divide(item.position_nonzero, item.flows),
                _safe_divide(item.position_positive, item.position_nonzero),
                _safe_divide(item.position_abs_sum, item.position_nonzero),
            )
        )
    return pd.DataFrame(rows), position_profiles


def add_clusters(profiles: pd.DataFrame, n_clusters: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    standardized = scaler.fit_transform(profiles[PROFILE_FEATURES])
    model = KMeans(n_clusters=n_clusters, n_init=30, random_state=seed)
    profiles["cluster"] = model.fit_predict(standardized)
    profiles["pca_1"], profiles["pca_2"] = (
        PCA(n_components=2, random_state=seed).fit_transform(standardized).T
    )
    return standardized, model.cluster_centers_


def build_cluster_summary(
    profiles: pd.DataFrame, standardized: np.ndarray, centers: np.ndarray
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for cluster in sorted(profiles["cluster"].unique()):
        mask = profiles["cluster"].to_numpy() == cluster
        center = centers[int(cluster)]
        dominant = np.argsort(np.abs(center))[::-1][:3]
        pattern_parts = [
            ("выше среднего: " if center[index] >= 0 else "ниже среднего: ")
            + FEATURE_LABELS_RU[PROFILE_FEATURES[index]]
            for index in dominant
        ]
        distances = np.linalg.norm(standardized[mask] - center, axis=1)
        members = profiles.loc[mask, "app_service"].to_numpy()
        representatives = members[np.argsort(distances)[:5]]
        row: dict[str, object] = {
            "cluster": int(cluster),
            "applications": int(mask.sum()),
            "flows": int(profiles.loc[mask, "flows"].sum()),
            "dominant_pattern": "; ".join(pattern_parts),
            "representative_applications": ", ".join(map(str, representatives)),
        }
        for feature in PROFILE_FEATURES:
            row[feature] = float(profiles.loc[mask, feature].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def build_nearest_neighbors(profiles: pd.DataFrame, standardized: np.ndarray) -> pd.DataFrame:
    labels = profiles["app_service"].astype(str).to_numpy()
    preferred = [label for label in PREFERRED_LABELS if label in set(labels)]
    rows: list[dict[str, object]] = []
    for label in preferred:
        index = int(np.flatnonzero(labels == label)[0])
        distances = np.linalg.norm(standardized - standardized[index], axis=1)
        for rank, neighbor_index in enumerate(np.argsort(distances)[1:6], start=1):
            rows.append(
                {
                    "app_service": label,
                    "rank": rank,
                    "nearest_application": labels[neighbor_index],
                    "standardized_distance": float(distances[neighbor_index]),
                }
            )
    return pd.DataFrame(rows)


def selected_labels(profiles: pd.DataFrame, maximum: int = 10) -> list[str]:
    available = set(profiles["app_service"].astype(str))
    selected = [label for label in PREFERRED_LABELS if label in available]
    if len(selected) < maximum:
        extremes: list[str] = []
        for feature in PROFILE_FEATURES:
            extremes.extend(profiles.nlargest(1, feature)["app_service"].astype(str).tolist())
        selected.extend(label for label in extremes if label not in selected)
    return selected[:maximum]
