"""Tests for the model factory (CPU, no pretrained weights downloaded)."""
from __future__ import annotations

import unittest

import torch

from src.model import ARCHITECTURES, build_model, count_parameters


class BuildModelTests(unittest.TestCase):
    def test_unetplusplus_forward_single_channel(self) -> None:
        model = build_model(arch="unetplusplus", encoder_name="resnet18", encoder_weights=None, in_channels=1)
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(2, 1, 64, 64))
        self.assertEqual(tuple(output.shape), (2, 5, 64, 64))

    def test_three_channel_input(self) -> None:
        model = build_model(arch="unetplusplus", encoder_name="resnet18", encoder_weights=None, in_channels=3)
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 5, 64, 64))

    def test_unet_shares_the_encoder_config(self) -> None:
        model = build_model(arch="unet", encoder_name="resnet18", encoder_weights=None, in_channels=1, encoder_depth=4)
        self.assertEqual(len(model.decoder.blocks), 4)

    def test_attention_is_arch_specific(self) -> None:
        model = build_model(arch="unetplusplus", encoder_name="resnet18", encoder_weights=None, decoder_attention_type="scse")
        self.assertIsNotNone(model)
        with self.assertRaises(ValueError):
            build_model(arch="unet", encoder_name="resnet18", encoder_weights=None, decoder_attention_type="scse")

    def test_decoder_depth_must_match(self) -> None:
        with self.assertRaises(ValueError):
            build_model(encoder_weights=None, encoder_depth=4, decoder_channels=(256, 128, 64, 32, 16))
        with self.assertRaises(ValueError):
            build_model(encoder_weights=None, encoder_depth=6)

    def test_unknown_architecture_and_encoder(self) -> None:
        with self.assertRaises(ValueError):
            build_model(arch="nope", encoder_weights=None)
        with self.assertRaises(Exception):
            build_model(encoder_name="not-an-encoder", encoder_weights=None)

    def test_parameter_count_is_positive(self) -> None:
        model = build_model(encoder_name="resnet18", encoder_weights=None)
        self.assertGreater(count_parameters(model), 1_000_000)
        self.assertLess(count_parameters(model), 100_000_000)

    def test_all_registered_architectures_build(self) -> None:
        for arch in ARCHITECTURES:
            with self.subTest(arch=arch):
                model = build_model(arch=arch, encoder_name="resnet18", encoder_weights=None, in_channels=1)
                model.eval()
                with torch.no_grad():
                    output = model(torch.randn(1, 1, 64, 64))
                self.assertEqual(output.shape[1], 5)


class PretrainedStemTests(unittest.TestCase):
    def test_single_channel_stem_sums_imagenet_kernels(self) -> None:
        """`patch_first_conv` must reduce the 3 RGB kernels to 1 by summing them.

        Exactly right for a replicated grayscale input; skipped when the Hugging
        Face Hub cannot be reached.
        """
        try:
            model = build_model(encoder_name="resnet18", encoder_weights="imagenet", in_channels=1)
        except RuntimeError as error:
            self.skipTest(f"pretrained weights unavailable: {error}")

        weight = model.encoder.conv1.weight
        self.assertEqual(tuple(weight.shape), (64, 1, 7, 7))
        reference = build_model(encoder_name="resnet18", encoder_weights="imagenet", in_channels=3)
        expected = reference.encoder.conv1.weight.sum(dim=1, keepdim=True)
        torch.testing.assert_close(weight.detach(), expected.detach(), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
