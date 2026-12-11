"""Building blocks shared by the packet-sequence networks.

Input contract for every model: a ``(batch, 30)`` integer tensor of signed TCP
payload sizes (positive = client to server, negative = server to client,
zero = padding after the end of the observed flow).
"""

from __future__ import annotations

import torch
from torch import nn

N_PACKETS = 30
N_FLOW_FEATURES = 6


class ResidualConvBlock(nn.Module):
    """Two dense 1D convolutions with batch norm and a residual connection."""

    def __init__(self, channels: int, *, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class DepthwiseResidualBlock(nn.Module):
    """Same block, but every convolution is split into depthwise + pointwise."""

    def __init__(self, channels: int, *, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size // 2) * dilation

        def separable() -> list[nn.Module]:
            return [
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
            ]

        self.net = nn.Sequential(
            *separable(),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            *separable(),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


def flow_features(packets: torch.Tensor, mask: torch.Tensor, max_packet_size: int) -> torch.Tensor:
    """Six flow-level aggregates appended to the pooled CNN representation.

    Columns: observed length, client packets, server packets, client bytes,
    server bytes, direction changes - each scaled to roughly ``[0, 1]``.
    Any recommendation to "add" one of these to a model must account for the
    fact that the CNN and MLP already receive them.
    """

    # clamp_min(1) keeps the first version's behaviour for empty flows.
    length = mask.sum(dim=1, keepdim=True).float().clamp_min(1.0)
    client_packets = packets.gt(0).sum(dim=1, keepdim=True).float()
    server_packets = packets.lt(0).sum(dim=1, keepdim=True).float()
    client_bytes = packets.clamp_min(0).sum(dim=1, keepdim=True).float()
    server_bytes = -packets.clamp_max(0).sum(dim=1, keepdim=True).float()
    direction_changes = (
        (mask[:, 1:] & mask[:, :-1] & packets[:, 1:].sign().ne(packets[:, :-1].sign()))
        .sum(dim=1, keepdim=True)
        .float()
    )
    byte_scale = float(N_PACKETS * max_packet_size)
    return torch.cat(
        [
            length / N_PACKETS,
            client_packets / N_PACKETS,
            server_packets / N_PACKETS,
            client_bytes / byte_scale,
            server_bytes / byte_scale,
            direction_changes / (N_PACKETS - 1),
        ],
        dim=1,
    )


def packet_inputs(
    packets: torch.Tensor,
    mask: torch.Tensor,
    *,
    size_embedding: nn.Embedding,
    direction_embedding: nn.Embedding,
    position_embedding: nn.Embedding,
    max_packet_size: int,
) -> torch.Tensor:
    """Per-packet representation ``(batch, 30, features)``.

    Concatenates size, direction and position embeddings with three scalar
    channels: signed size, absolute size (both divided by ``max_packet_size``)
    and the padding mask.  Embedding index 0 is reserved for padding and sizes
    are clamped to ``max_packet_size``.
    """

    magnitude = (packets.abs().clamp_max(max_packet_size) + 1).masked_fill(~mask, 0)
    direction = torch.where(mask, packets.gt(0).long() + 1, 0)
    positions = torch.arange(packets.shape[1], device=packets.device).expand(packets.size(0), -1)
    scaled = (packets.float() / float(max_packet_size)).unsqueeze(-1)
    return torch.cat(
        [
            size_embedding(magnitude),
            direction_embedding(direction),
            position_embedding(positions),
            scaled,
            scaled.abs(),
            mask.float().unsqueeze(-1),
        ],
        dim=-1,
    )


def masked_pool(encoded: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Concatenate masked mean and masked max over the packet axis."""

    float_mask = mask.unsqueeze(1).float()
    denominator = float_mask.sum(dim=2).clamp_min(1.0)
    average = (encoded * float_mask).sum(dim=2) / denominator
    maximum = encoded.masked_fill(~mask.unsqueeze(1), -1e4).amax(dim=2)
    return torch.cat([average, maximum], dim=1)
