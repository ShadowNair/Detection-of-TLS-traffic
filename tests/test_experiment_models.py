import unittest

import torch

from traffic_detection.experiment_models import (
    build_model,
    config_from_checkpoint,
    default_model_config,
    parameter_count,
)


class ExperimentModelTests(unittest.TestCase):
    def test_all_presets_have_common_output_contract(self):
        packets = torch.zeros((4, 30), dtype=torch.int16)
        packets[0, :4] = torch.tensor([64, -1460, -210, 80], dtype=torch.int16)
        for name in ("baseline_cnn", "tiny_cnn", "micro_cnn", "depthwise_cnn", "mlp"):
            with self.subTest(name=name):
                model = build_model(default_model_config(name, 11))
                logits = model(packets)
                self.assertEqual(tuple(logits.shape), (4, 11))
                self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_compact_presets_are_smaller_than_baseline(self):
        baseline = parameter_count(build_model(default_model_config("baseline_cnn", 252)))
        for name in ("tiny_cnn", "micro_cnn", "depthwise_cnn", "mlp"):
            with self.subTest(name=name):
                candidate = parameter_count(build_model(default_model_config(name, 252)))
                self.assertLess(candidate, baseline)

    def test_old_checkpoint_defaults_to_baseline(self):
        config = config_from_checkpoint({"num_classes": 7})
        self.assertEqual(config.name, "baseline_cnn")
        self.assertEqual(config.num_classes, 7)


if __name__ == "__main__":
    unittest.main()
