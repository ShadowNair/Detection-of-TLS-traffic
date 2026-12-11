"""The efficiency experiment plan (version 2), shared by the Colab and analysis notebooks.

Each stage answers one question raised about version 1:

* ``LR_CHECK``  - are the training settings reasonable for *each* architecture?
* ``FINAL``     - quality when trained until early stopping, not at a fixed 12-epoch budget;
* ``ABLATION``  - which of the simultaneous baseline -> TinyCNN changes causes the drop;
* ``DISTILLATION`` and the CatBoost / ONNX candidates - concrete attempts to get
  baseline quality at lower cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TINY_WIDTH = 80  # width chosen for TinyCNN in version 1 (one-factor experiment 48/64/80)


@dataclass(frozen=True)
class RunPlan:
    name: str
    preset: str
    change: str = ""
    overrides: dict[str, str] = field(default_factory=dict)
    seed: int = 42

    def model_args(self) -> list[str]:
        args = ["--preset", self.preset, "--seed", str(self.seed)]
        for key, value in self.overrides.items():
            args += [f"--{key}", value]
        return args


BASELINE = RunPlan("baseline", "baseline_cnn", "исходная CNN")
TINY = RunPlan("tiny", "tiny_cnn", "TinyCNN (v1)", {"hidden-dim": str(TINY_WIDTH)})

# Stage A: learning-rate check on a class-capped subset.
LR_CHECK_MODELS = (BASELINE, TINY)
LR_CHECK_RATES = (1e-3, 2e-3, 4e-3)
LR_CHECK_CAP_PER_CLASS = 5_000
LR_CHECK_MAX_EPOCHS = 15
LR_CHECK_PATIENCE = 3

# Stage B: training until early stopping on the full train part.
FINAL_MAX_EPOCHS = 60
FINAL_PATIENCE = 4

# Stage E: baseline -> TinyCNN one group of fields at a time, equal budget (v1 protocol:
# 12 one-cycle epochs).  The six differing fields are changed in four runs; ``abl_head``
# changes three of them together (classifier width, dropout - which also sets the
# dropout inside the conv blocks - and the position embedding).
ABLATION_EPOCHS = 12
ABLATION_CAP_PER_CLASS = 20_000  # 38 % of train (2 854 436 rows); set 0 to run on the full train part
ABLATION = (
    RunPlan("abl_reference", "baseline_cnn", "исходная CNN (референс)"),
    RunPlan("abl_reference_seed43", "baseline_cnn", "референс, другой seed (шум)", seed=43),
    RunPlan("abl_size16", "baseline_cnn", "size embedding 32 -> 16", {"size-embedding-dim": "16"}),
    RunPlan("abl_hidden80", "baseline_cnn", "каналы 96 -> 80", {"hidden-dim": "80"}),
    RunPlan(
        "abl_two_blocks", "baseline_cnn", "3 блока -> 2 (без dilated, RF 21 -> 13)", {"blocks": "3:1,5:1"}
    ),
    RunPlan(
        "abl_head",
        "baseline_cnn",
        "голова 192 -> 128, dropout 0.2 -> 0.15, position 8 -> 6",
        {"classifier-dim": "128", "dropout": "0.15", "position-embedding-dim": "6"},
    ),
    RunPlan("abl_tiny", "tiny_cnn", "все изменения сразу (TinyCNN)", {"hidden-dim": str(TINY_WIDTH)}),
    RunPlan(
        "abl_tiny_seed43", "tiny_cnn", "TinyCNN, другой seed (шум)", {"hidden-dim": str(TINY_WIDTH)}, seed=43
    ),
    RunPlan(
        "abl_tiny_size32",
        "tiny_cnn",
        "TinyCNN, но size embedding 16 -> 32",
        {"hidden-dim": str(TINY_WIDTH), "size-embedding-dim": "32"},
    ),
)

# Stage D: distillation of TinyCNN from the converged baseline.
DISTILLATION = RunPlan("tiny_kd", "tiny_cnn", "TinyCNN + distillation", {"hidden-dim": str(TINY_WIDTH)})
DISTILL_ALPHA = 0.5
DISTILL_TEMPERATURE = 2.0

# Model-selection rule, taken unchanged from version 1 (set before the version-2 runs).
MAX_F1_DROP = 0.003
