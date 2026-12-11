"""Configurable 1D CNN over 30 signed packet sizes."""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig
from .layers import (
    N_FLOW_FEATURES,
    N_PACKETS,
    DepthwiseResidualBlock,
    ResidualConvBlock,
    flow_features,
    masked_pool,
    packet_inputs,
)


class PacketCNN(nn.Module):
    """Embeddings -> 1x1 projection -> residual blocks -> masked pooling -> MLP head.

    Attribute names match the first project version, so its ``best.pt``
    checkpoints load without key remapping.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.architecture != "cnn":
            raise ValueError(f"PacketCNN cannot build architecture {config.architecture!r}")
        self.config = config
        self.max_packet_size = config.max_packet_size
        self.size_embedding = nn.Embedding(
            config.max_packet_size + 2, config.size_embedding_dim, padding_idx=0
        )
        self.direction_embedding = nn.Embedding(3, config.direction_embedding_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(N_PACKETS, config.position_embedding_dim)

        input_dim = (
            config.size_embedding_dim + config.direction_embedding_dim + config.position_embedding_dim + 3
        )
        self.projection = nn.Sequential(
            nn.Conv1d(input_dim, config.hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(config.hidden_dim),
            nn.GELU(),
        )
        block_type = DepthwiseResidualBlock if config.conv_type == "depthwise" else ResidualConvBlock
        self.encoder = nn.Sequential(
            *[
                block_type(
                    config.hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=config.dropout / 2,
                )
                for kernel_size, dilation in config.blocks
            ]
        )
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_dim * 2 + N_FLOW_FEATURES, config.classifier_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.classifier_dim, config.num_classes),
        )

    def forward(self, packets: torch.Tensor) -> torch.Tensor:
        packets = packets.long()
        mask = packets.ne(0)
        per_packet = packet_inputs(
            packets,
            mask,
            size_embedding=self.size_embedding,
            direction_embedding=self.direction_embedding,
            position_embedding=self.position_embedding,
            max_packet_size=self.max_packet_size,
        )
        encoded = self.encoder(self.projection(per_packet.transpose(1, 2)))
        pooled = torch.cat(
            [masked_pool(encoded, mask), flow_features(packets, mask, self.max_packet_size)],
            dim=1,
        )
        return self.classifier(pooled)
