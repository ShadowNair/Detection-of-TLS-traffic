import dataclasses

import pytest
import torch

from traffic_detection.models import (
    PRESET_NAMES,
    ModelConfig,
    build_model,
    config_from_checkpoint,
    multiply_accumulates_per_flow,
    parameter_count,
    preset,
    with_overrides,
)


def sample_packets() -> torch.Tensor:
    packets = torch.zeros((4, 30), dtype=torch.int16)
    packets[0, :4] = torch.tensor([64, -1460, -210, 80], dtype=torch.int16)
    packets[1, :3] = torch.tensor([-100, -200, 64], dtype=torch.int16)
    packets[2, :] = 1448
    return packets


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_presets_share_the_input_output_contract(name):
    model = build_model(preset(name, 11)).eval()
    logits = model(sample_packets())
    assert logits.shape == (4, 11)
    assert torch.isfinite(logits).all()


def test_forward_and_backward():
    model = build_model(preset("baseline_cnn", 7))
    loss = torch.nn.CrossEntropyLoss()(model(sample_packets()[:3]), torch.tensor([0, 1, 2]))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


# Fields that change the network itself (name/num_classes are covered separately).
STRUCTURAL_CHANGES = {
    "blocks": ((3, 1), (5, 1)),
    "conv_type": "depthwise",
    "max_packet_size": 1024,
    "size_embedding_dim": 16,
    "direction_embedding_dim": 2,
    "position_embedding_dim": 4,
    "hidden_dim": 40,
    "classifier_dim": 64,
}


@pytest.mark.parametrize("base", ["baseline_cnn", "tiny_cnn", "depthwise_cnn"])
@pytest.mark.parametrize("field", sorted(STRUCTURAL_CHANGES))
def test_every_override_changes_the_built_network(base, field):
    """Regression test: version 1 silently ignored overrides of baseline_cnn."""

    config = preset(base, 252)
    value = STRUCTURAL_CHANGES[field]
    if getattr(config, field) == value:
        pytest.skip("preset already has this value")
    changed = with_overrides(config, **{field: value})
    before = {k: v.shape for k, v in build_model(config).state_dict().items()}
    after = {k: v.shape for k, v in build_model(changed).state_dict().items()}
    assert before != after


def test_dropout_override_reaches_the_modules():
    model = build_model(with_overrides(preset("baseline_cnn", 5), dropout=0.37))
    rates = {m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)}
    assert rates == {0.37, 0.37 / 2}


@pytest.mark.parametrize("field", ["hidden_dim", "classifier_dim"])
def test_mlp_overrides_change_the_built_network(field):
    config = preset("mlp", 252)
    changed = with_overrides(config, **{field: STRUCTURAL_CHANGES[field]})
    before = {k: v.shape for k, v in build_model(config).state_dict().items()}
    after = {k: v.shape for k, v in build_model(changed).state_dict().items()}
    assert before != after


@pytest.mark.parametrize(
    "field", ["blocks", "conv_type", "size_embedding_dim", "direction_embedding_dim", "position_embedding_dim"]
)
def test_mlp_rejects_overrides_it_would_ignore(field):
    """The MLP has no embeddings or convolutions: such an override must not be recorded silently."""

    with pytest.raises(ValueError, match="does not use"):
        with_overrides(preset("mlp", 252), **{field: STRUCTURAL_CHANGES[field]})


def test_unknown_override_is_an_error():
    with pytest.raises(ValueError):
        with_overrides(preset("baseline_cnn", 5), hidden=12)


def test_version1_parameter_counts_are_reproduced():
    # Numbers reported for the first Colab run (252 classes).
    assert parameter_count(build_model(preset("baseline_cnn", 252))) == 361_304
    assert parameter_count(build_model(with_overrides(preset("tiny_cnn", 252), hidden_dim=80))) == 192_396
    assert parameter_count(build_model(preset("depthwise_cnn", 252))) == 111_516
    assert parameter_count(build_model(preset("mlp", 252))) == 76_220


def test_version1_configs_are_read_with_their_structure():
    legacy_tiny = {
        "name": "tiny_cnn",
        "num_classes": 252,
        "max_packet_size": 2048,
        "size_embedding_dim": 16,
        "direction_embedding_dim": 4,
        "position_embedding_dim": 6,
        "hidden_dim": 80,
        "classifier_dim": 128,
        "dropout": 0.15,
    }
    config = config_from_checkpoint({"model_config": legacy_tiny})
    assert config.blocks == ((3, 1), (5, 1)) and config.conv_type == "dense"
    assert config_from_checkpoint({"num_classes": 7}) == preset("baseline_cnn", 7)


def test_config_round_trip_through_json_dict():
    config = with_overrides(preset("tiny_cnn", 9), blocks=((3, 1), (3, 2)))
    assert ModelConfig.from_dict(config.to_dict()) == config


def test_receptive_field_and_compute_accounting():
    baseline, tiny = preset("baseline_cnn", 252), preset("tiny_cnn", 252)
    assert baseline.receptive_field() == 21
    assert tiny.receptive_field() == 13
    depthwise = preset("depthwise_cnn", 252)
    assert multiply_accumulates_per_flow(depthwise) < multiply_accumulates_per_flow(
        dataclasses.replace(depthwise, conv_type="dense")
    )


def test_class_order_check_accepts_only_label_indices_in_order():
    from traffic_detection.evaluation.metrics import check_class_order

    check_class_order([0, 1, 2], 3)
    for wrong in ([0, 2, 1], [0, 1], ["a", "b", "c"]):
        with pytest.raises(ValueError):
            check_class_order(wrong, 3)


def test_holdout_override_report_counts_fixed_and_broken_rows():
    import numpy as np

    from traffic_detection.evaluation.holdout import override_report, paired_bootstrap_macro_f1_delta

    target = np.array([0, 0, 1, 1, 2, 2])
    base = np.array([0, 1, 1, 1, 2, 0])
    lookup = np.array([-1, 0, 0, 1, -1, 1])  # fixes row 1, breaks row 2, keeps row 3, row 5 stays wrong
    report = override_report(target, base, lookup, 3)
    assert report["covered_rows"] == 4
    assert report["changed_rows"] == 3
    assert (report["fixed_rows"], report["broken_rows"], report["changed_both_wrong_rows"]) == (1, 1, 1)
    assert report["lookup_accuracy_on_covered"] == pytest.approx(0.5)
    assert report["model_accuracy_on_covered"] == pytest.approx(0.5)

    empty = override_report(target, base, np.full(6, -1), 3)
    assert empty["covered_rows"] == 0 and empty["lookup_accuracy_on_covered"] is None
    assert empty["macro_f1_delta"] == 0.0

    same = paired_bootstrap_macro_f1_delta(target, base, base, 3, n_resamples=20)
    assert same["delta"] == 0.0 and same["ci95_low"] == 0.0 and same["ci95_high"] == 0.0
    better = paired_bootstrap_macro_f1_delta(target, target, base, 3, n_resamples=50)
    assert better["delta"] > 0 and better["ci95_low"] <= better["delta"] <= better["ci95_high"]
