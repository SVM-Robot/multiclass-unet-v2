"""Round-trip test for checkpoint saving/loading (no pretrained weights needed)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.lit_module import SegLitModule, load_trained_module


class CheckpointRoundTripTests(unittest.TestCase):
    def _module(self, **overrides) -> SegLitModule:
        kwargs = dict(
            arch="unetplusplus",
            encoder_name="resnet18",
            encoder_weights="none",
            in_channels=1,
            num_classes=5,
            encoder_depth=3,
            decoder_channels=(32, 16, 8),
            seg_loss="ce",
            dice_weight=0.5,
            class_weights=[0.5, 4.0, 4.0, 5.0, 4.0],
            lr=2e-4,
            optimizer="adamw",
            weight_decay=1e-4,
        )
        kwargs.update(overrides)
        return SegLitModule(**kwargs)

    def test_hyperparameters_survive_a_save_load_cycle(self) -> None:
        module = self._module()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fake.ckpt"
            torch.save(
                {
                    "state_dict": module.state_dict(),
                    "hyper_parameters": dict(module.hparams),
                    "epoch": 0,
                    "global_step": 0,
                },
                path,
            )
            loaded, raw = load_trained_module(path)
            self.assertEqual(raw["epoch"], 0)

        self.assertEqual(loaded.hparams.arch, "unetplusplus")
        self.assertEqual(loaded.hparams.encoder_name, "resnet18")
        self.assertEqual(loaded.hparams.in_channels, 1)
        self.assertEqual(loaded.hparams.num_classes, 5)
        self.assertEqual(tuple(loaded.hparams.decoder_channels), (32, 16, 8))
        self.assertAlmostEqual(loaded.hparams.dice_weight, 0.5)
        self.assertEqual(list(loaded.hparams.class_weights), [0.5, 4.0, 4.0, 5.0, 4.0])
        self.assertFalse(loaded.training)

    def test_weights_are_preserved(self) -> None:
        module = self._module()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fake.ckpt"
            torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, path)
            loaded, _ = load_trained_module(path)

        before = module.model.encoder.conv1.weight.detach()
        after = loaded.model.encoder.conv1.weight.detach()
        torch.testing.assert_close(before, after)

    def test_loss_configuration_matches_the_saved_weights(self) -> None:
        module = self._module(seg_loss="focal", focal_gamma=3.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fake.ckpt"
            torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, path)
            loaded, _ = load_trained_module(path)
        self.assertEqual(loaded.hparams.seg_loss, "focal")
        self.assertAlmostEqual(loaded.hparams.focal_gamma, 3.0)
        self.assertEqual(loaded.criterion.dice_weight, 0.5)

    def test_forward_pass_of_a_loaded_module(self) -> None:
        module = self._module()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fake.ckpt"
            torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, path)
            loaded, _ = load_trained_module(path)
        with torch.no_grad():
            output = loaded(torch.randn(1, 1, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 5, 64, 64))


if __name__ == "__main__":
    unittest.main()
