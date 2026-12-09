"""Compact neural baselines for deployment-oriented experiments.

All models accept the same ``(batch, 30)`` signed ``int16`` packet matrix as
``PacketCNN``.  Keeping preprocessing inside the model makes model-only and
end-to-end latency comparable and keeps TorchScript/ONNX export self-contained.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from .model import PacketCNN, ResidualConvBlock


@dataclass(frozen=True)
class ModelConfig:
    name: str
    num_classes: int
    max_packet_size: int = 2048
    size_embedding_dim: int = 16
    direction_embedding_dim: int = 4
    position_embedding_dim: int = 6
    hidden_dim: int = 64
    classifier_dim: int = 128
    dropout: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DepthwiseResidualBlock(nn.Module):
    """Residual temporal block with depthwise and pointwise convolutions."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = (kernel_size // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class CompactPacketCNN(nn.Module):
    """Configurable smaller CNN with the same input contract as ``PacketCNN``."""

    def __init__(self, config: ModelConfig, *, depthwise: bool = False) -> None:
        super().__init__()
        self.config = config
        self.max_packet_size = config.max_packet_size
        self.size_embedding = nn.Embedding(
            config.max_packet_size + 2,
            config.size_embedding_dim,
            padding_idx=0,
        )
        self.direction_embedding = nn.Embedding(
            3, config.direction_embedding_dim, padding_idx=0
        )
        self.position_embedding = nn.Embedding(30, config.position_embedding_dim)

        input_dim = (
            config.size_embedding_dim
            + config.direction_embedding_dim
            + config.position_embedding_dim
            + 3
        )
        self.projection = nn.Sequential(
            nn.Conv1d(input_dim, config.hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(config.hidden_dim),
            nn.GELU(),
        )
        block = DepthwiseResidualBlock if depthwise else ResidualConvBlock
        block_specs = ((3, 1), (5, 1)) if not depthwise else ((3, 1), (5, 1), (3, 2))
        self.encoder = nn.Sequential(
            *[
                block(
                    config.hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=config.dropout / 2,
                )
                for kernel_size, dilation in block_specs
            ]
        )
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_dim * 2 + 6, config.classifier_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.classifier_dim, config.num_classes),
        )

    def forward(self, packets: torch.Tensor) -> torch.Tensor:
        packets = packets.long()
        mask = packets.ne(0)
        magnitude = packets.abs().clamp_max(self.max_packet_size) + 1
        magnitude = magnitude.masked_fill(~mask, 0)
        direction = torch.where(mask, packets.gt(0).long() + 1, 0)
        positions = torch.arange(30, device=packets.device).expand(packets.size(0), -1)

        normalized_size = (packets.float() / float(self.max_packet_size)).unsqueeze(-1)
        x = torch.cat(
            [
                self.size_embedding(magnitude),
                self.direction_embedding(direction),
                self.position_embedding(positions),
                normalized_size,
                normalized_size.abs(),
                mask.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        x = self.encoder(self.projection(x.transpose(1, 2)))

        float_mask = mask.unsqueeze(1).float()
        denom = float_mask.sum(dim=2).clamp_min(1.0)
        avg_pool = (x * float_mask).sum(dim=2) / denom
        max_pool = x.masked_fill(~mask.unsqueeze(1), -1e4).amax(dim=2)
        global_features = _global_features(packets, mask, denom, self.max_packet_size)
        return self.classifier(torch.cat([avg_pool, max_pool, global_features], dim=1))


class PacketMLP(nn.Module):
    """Fast non-convolutional baseline operating directly on 30 packets."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.max_packet_size = config.max_packet_size
        # Signed size, absolute size and presence mask for each position, plus
        # the same six global features as the CNN.
        input_dim = 30 * 3 + 6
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
        normalized = packets.float() / float(self.max_packet_size)
        denom = mask.sum(dim=1, keepdim=True).float().clamp_min(1.0)
        global_features = _global_features(
            packets, mask, denom, self.max_packet_size
        )
        features = torch.cat(
            [normalized, normalized.abs(), mask.float(), global_features], dim=1
        )
        return self.classifier(features)


def _global_features(
    packets: torch.Tensor,
    mask: torch.Tensor,
    denom: torch.Tensor,
    max_packet_size: int,
) -> torch.Tensor:
    positive = packets.gt(0)
    negative = packets.lt(0)
    positive_count = positive.sum(dim=1, keepdim=True).float() / 30.0
    negative_count = negative.sum(dim=1, keepdim=True).float() / 30.0
    positive_bytes = packets.clamp_min(0).sum(dim=1, keepdim=True).float()
    negative_bytes = -packets.clamp_max(0).sum(dim=1, keepdim=True).float()
    byte_scale = float(30 * max_packet_size)
    direction_changes = (
        mask[:, 1:]
        & mask[:, :-1]
        & packets[:, 1:].sign().ne(packets[:, :-1].sign())
    ).sum(dim=1, keepdim=True).float() / 29.0
    return torch.cat(
        [
            denom / 30.0,
            positive_count,
            negative_count,
            positive_bytes / byte_scale,
            negative_bytes / byte_scale,
            direction_changes,
        ],
        dim=1,
    )


def default_model_config(name: str, num_classes: int) -> ModelConfig:
    presets = {
        "baseline_cnn": ModelConfig(
            name="baseline_cnn",
            num_classes=num_classes,
            size_embedding_dim=32,
            direction_embedding_dim=4,
            position_embedding_dim=8,
            hidden_dim=96,
            classifier_dim=192,
            dropout=0.2,
        ),
        "tiny_cnn": ModelConfig(
            name="tiny_cnn",
            num_classes=num_classes,
            size_embedding_dim=16,
            position_embedding_dim=6,
            hidden_dim=64,
            classifier_dim=128,
            dropout=0.15,
        ),
        "micro_cnn": ModelConfig(
            name="micro_cnn",
            num_classes=num_classes,
            size_embedding_dim=8,
            direction_embedding_dim=2,
            position_embedding_dim=4,
            hidden_dim=32,
            classifier_dim=64,
            dropout=0.12,
        ),
        "depthwise_cnn": ModelConfig(
            name="depthwise_cnn",
            num_classes=num_classes,
            size_embedding_dim=16,
            position_embedding_dim=6,
            hidden_dim=64,
            classifier_dim=128,
            dropout=0.15,
        ),
        "mlp": ModelConfig(
            name="mlp",
            num_classes=num_classes,
            hidden_dim=96,
            classifier_dim=128,
            dropout=0.2,
        ),
    }
    if name not in presets:
        raise ValueError(f"Unknown model {name!r}; choose one of {sorted(presets)}")
    return presets[name]


def build_model(config: ModelConfig) -> nn.Module:
    if config.name == "baseline_cnn":
        # Intentionally keep the historical architecture byte-for-byte
        # compatible with existing ``best.pt`` checkpoints.
        return PacketCNN(num_classes=config.num_classes)
    if config.name in {"tiny_cnn", "micro_cnn"}:
        return CompactPacketCNN(config, depthwise=False)
    if config.name == "depthwise_cnn":
        return CompactPacketCNN(config, depthwise=True)
    if config.name == "mlp":
        return PacketMLP(config)
    raise ValueError(f"Unknown model name: {config.name}")


def config_from_checkpoint(checkpoint: dict[str, Any]) -> ModelConfig:
    raw = checkpoint.get("model_config")
    if raw is None:
        return default_model_config("baseline_cnn", int(checkpoint["num_classes"]))
    return ModelConfig(**raw)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def parameter_bytes(model: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
