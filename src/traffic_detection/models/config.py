"""Model configuration and named presets.

Every field of :class:`ModelConfig` is consumed by the CNN (``architecture="cnn"``);
``tests/test_models.py`` checks this by changing each structural field of the CNN
presets and asserting that the built network changes.  The MLP has no embeddings
and no convolutions, so it does not use the fields listed in
:data:`CNN_ONLY_FIELDS`; :func:`with_overrides` refuses to override them for an
MLP instead of recording a value that the network would ignore.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal

Architecture = Literal["cnn", "mlp"]
ConvType = Literal["dense", "depthwise"]
BlockSpec = tuple[tuple[int, int], ...]  # (kernel_size, dilation) per residual block

# Fields read only by PacketCNN.  PacketMLP ignores them.
CNN_ONLY_FIELDS = (
    "conv_type",
    "blocks",
    "size_embedding_dim",
    "direction_embedding_dim",
    "position_embedding_dim",
)

BASELINE_BLOCKS: BlockSpec = ((3, 1), (5, 1), (3, 2))
TWO_BLOCKS: BlockSpec = ((3, 1), (5, 1))


@dataclass(frozen=True)
class ModelConfig:
    name: str
    num_classes: int
    architecture: Architecture = "cnn"
    conv_type: ConvType = "dense"
    blocks: BlockSpec = BASELINE_BLOCKS
    max_packet_size: int = 2048
    size_embedding_dim: int = 32
    direction_embedding_dim: int = 4
    position_embedding_dim: int = 8
    hidden_dim: int = 96
    classifier_dim: int = 192
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if self.architecture not in ("cnn", "mlp"):
            raise ValueError(f"Unknown architecture {self.architecture!r}")
        if self.conv_type not in ("dense", "depthwise"):
            raise ValueError(f"Unknown conv_type {self.conv_type!r}")
        if self.architecture == "cnn" and not self.blocks:
            raise ValueError("A CNN needs at least one residual block")
        for kernel, dilation in self.blocks:
            if kernel % 2 == 0 or kernel < 1 or dilation < 1:
                raise ValueError(f"Invalid block (kernel={kernel}, dilation={dilation})")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["blocks"] = [list(block) for block in self.blocks]
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        """Restore a config, including configs written by the first project version.

        Version 1 stored only sizes; architecture, conv type and blocks were
        implied by the preset name.
        """

        data = dict(raw)
        legacy = LEGACY_STRUCTURE.get(data.get("name", ""), {})
        for key, value in legacy.items():
            data.setdefault(key, value)
        if "blocks" in data:
            data["blocks"] = tuple(tuple(int(v) for v in block) for block in data["blocks"])
        known = {field.name for field in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown model config fields: {sorted(unknown)}")
        return cls(**data)

    def receptive_field(self) -> int:
        """Number of neighbouring packets that can influence one encoder output."""

        if self.architecture != "cnn":
            return 0
        # Each residual block has two convolutions with the same kernel/dilation.
        return 1 + sum(2 * (kernel - 1) * dilation for kernel, dilation in self.blocks)


# Structure of version-1 presets, used to read their checkpoints.
LEGACY_STRUCTURE: dict[str, dict[str, Any]] = {
    "baseline_cnn": {"architecture": "cnn", "conv_type": "dense", "blocks": BASELINE_BLOCKS},
    "tiny_cnn": {"architecture": "cnn", "conv_type": "dense", "blocks": TWO_BLOCKS},
    "depthwise_cnn": {
        "architecture": "cnn",
        "conv_type": "depthwise",
        "blocks": BASELINE_BLOCKS,
    },
    "mlp": {"architecture": "mlp", "blocks": ()},
}


def preset(name: str, num_classes: int) -> ModelConfig:
    """Named starting points.  Use :func:`dataclasses.replace` for variations."""

    presets = {
        "baseline_cnn": ModelConfig(name="baseline_cnn", num_classes=num_classes),
        "tiny_cnn": ModelConfig(
            name="tiny_cnn",
            num_classes=num_classes,
            blocks=TWO_BLOCKS,
            size_embedding_dim=16,
            position_embedding_dim=6,
            hidden_dim=64,
            classifier_dim=128,
            dropout=0.15,
        ),
        "depthwise_cnn": ModelConfig(
            name="depthwise_cnn",
            num_classes=num_classes,
            conv_type="depthwise",
            size_embedding_dim=16,
            position_embedding_dim=6,
            hidden_dim=64,
            classifier_dim=128,
            dropout=0.15,
        ),
        "mlp": ModelConfig(
            name="mlp",
            num_classes=num_classes,
            architecture="mlp",
            blocks=(),
            hidden_dim=96,
            classifier_dim=128,
            dropout=0.2,
        ),
    }
    if name not in presets:
        raise ValueError(f"Unknown preset {name!r}; choose one of {sorted(presets)}")
    return presets[name]


PRESET_NAMES = ("baseline_cnn", "tiny_cnn", "depthwise_cnn", "mlp")


def with_overrides(config: ModelConfig, **overrides: Any) -> ModelConfig:
    """Apply non-``None`` overrides; unknown or unused names raise instead of being dropped."""

    known = {field.name for field in fields(ModelConfig)}
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(f"Unknown model config fields: {sorted(unknown)}")
    changes = {key: value for key, value in overrides.items() if value is not None}
    result = replace(config, **changes)
    if result.architecture == "mlp":
        ignored = sorted(set(changes) & set(CNN_ONLY_FIELDS))
        if ignored:
            raise ValueError(f"The MLP does not use {ignored}; overriding them would have no effect")
    return result
