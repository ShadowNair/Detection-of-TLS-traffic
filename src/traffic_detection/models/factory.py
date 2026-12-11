"""Model construction, checkpoint loading and size/compute accounting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import ModelConfig, preset
from .layers import N_FLOW_FEATURES, N_PACKETS
from .packet_cnn import PacketCNN
from .packet_mlp import PacketMLP


def build_model(config: ModelConfig) -> nn.Module:
    if config.architecture == "cnn":
        return PacketCNN(config)
    if config.architecture == "mlp":
        return PacketMLP(config)
    raise ValueError(f"Unknown architecture: {config.architecture}")


def config_from_checkpoint(checkpoint: dict[str, Any]) -> ModelConfig:
    """Main-task checkpoints have no ``model_config`` and always hold the baseline."""

    raw = checkpoint.get("model_config")
    if raw is None:
        return preset("baseline_cnn", int(checkpoint["num_classes"]))
    return ModelConfig.from_dict(raw)


def load_checkpoint(path: Path | str, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Return an evaluation-mode model and the raw checkpoint dictionary."""

    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = build_model(config_from_checkpoint(checkpoint))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def parameter_bytes(model: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def multiply_accumulates_per_flow(config: ModelConfig) -> int:
    """Analytic multiply-accumulate count of one forward pass for one flow.

    Embedding lookups, normalisation and activations are not counted.  The
    number is used to separate *arithmetic* cost from *per-operator overhead*
    when interpreting batch-1 latency.
    """

    if config.architecture == "mlp":
        hidden = config.hidden_dim * 2
        return (
            (N_PACKETS * 3 + N_FLOW_FEATURES) * hidden
            + hidden * config.classifier_dim
            + config.classifier_dim * config.num_classes
        )

    channels = config.hidden_dim
    input_dim = config.size_embedding_dim + config.direction_embedding_dim + config.position_embedding_dim + 3
    total = input_dim * channels * N_PACKETS
    for kernel, _ in config.blocks:
        if config.conv_type == "depthwise":
            per_conv = (channels * kernel + channels * channels) * N_PACKETS
        else:
            per_conv = channels * channels * kernel * N_PACKETS
        total += 2 * per_conv
    total += (channels * 2 + N_FLOW_FEATURES) * config.classifier_dim
    total += config.classifier_dim * config.num_classes
    return total
