"""Memory-mapped packet dataset with vectorised batch reads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class MemmapPacketDataset(Dataset):
    def __init__(
        self,
        x_path: str | Path,
        y_path: str | Path | None = None,
        indices: np.ndarray | None = None,
    ) -> None:
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r") if y_path is not None else None
        self.indices = indices

    def __len__(self) -> int:
        return len(self.x) if self.indices is None else len(self.indices)

    def __getitem__(self, item: int):
        row = item if self.indices is None else int(self.indices[item])
        x = torch.from_numpy(np.asarray(self.x[row], dtype=np.int16).copy())
        if self.y is None:
            return x
        return x, int(self.y[row])

    def __getitems__(self, items: list[int]):
        """Read a DataLoader batch with one vectorized memmap access.

        Recent PyTorch versions call ``__getitems__`` when automatic batching
        is enabled.  This avoids thousands of independent NumPy memmap reads
        for a large batch while preserving the standard Dataset interface.
        """

        local = np.asarray(items, dtype=np.intp)
        rows = local if self.indices is None else np.asarray(self.indices[local])
        batch = np.asarray(self.x[rows], dtype=np.int16).copy()
        tensors = [torch.from_numpy(batch[index]) for index in range(len(batch))]
        if self.y is None:
            return tensors
        labels = np.asarray(self.y[rows])
        return [(tensor, int(label)) for tensor, label in zip(tensors, labels, strict=True)]


def make_packet_loader(
    data_dir: Path,
    indices: np.ndarray | None,
    *,
    batch_size: int,
    workers: int,
    shuffle: bool,
    pin_memory: bool,
    with_labels: bool = True,
) -> DataLoader:
    """DataLoader over ``train_packets.npy`` rows selected by ``indices``."""

    dataset = MemmapPacketDataset(
        data_dir / "train_packets.npy",
        data_dir / "train_labels.npy" if with_labels else None,
        indices,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )
