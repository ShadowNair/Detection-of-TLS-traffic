"""Fully connected baseline without convolutions."""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig
from .layers import N_FLOW_FEATURES, N_PACKETS, flow_features


class PacketMLP(nn.Module):
    """Signed size, absolute size and mask of each position plus flow features."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.architecture != "mlp":
            raise ValueError(f"PacketMLP cannot build architecture {config.architecture!r}")
        self.config = config
        self.max_packet_size = config.max_packet_size
        input_dim = N_PACKETS * 3 + N_FLOW_FEATURES
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim * 2),
            nn.LayerNorm(config.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 2, config.classifier_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.classifier_dim, config.num_classes),
        )

    def forward(self, packets: torch.Tensor) -> torch.Tensor:
        packets = packets.long()
        mask = packets.ne(0)
        scaled = packets.float() / float(self.max_packet_size)
        features = torch.cat(
            [scaled, scaled.abs(), mask.float(), flow_features(packets, mask, self.max_packet_size)],
            dim=1,
        )
        return self.classifier(features)
