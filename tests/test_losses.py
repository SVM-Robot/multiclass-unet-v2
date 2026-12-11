"""Tests for the loss composition and class weighting."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from src.losses import (
    ComboLoss,
    class_weights_for,
    describe_class_weights,
    inverse_frequency_weights,
)


class ClassWeightTests(unittest.TestCase):
    def test_sqrt_inverse_frequency_formula(self) -> None:
        frequencies = np.array([0.8, 0.1, 0.05, 0.001, 0.049])
        weights = inverse_frequency_weights(frequencies, min_weight=0.0, max_weight=1e9)
        median = float(np.median(frequencies))
        expected = np.sqrt(median / frequencies)
        np.testing.assert_allclose(weights, expected, rtol=1e-9)

    def test_clipping_bounds_the_rare_class(self) -> None:
        frequencies = np.array([0.84, 0.062, 0.053, 0.00115, 0.043])
        weights = inverse_frequency_weights(frequencies, min_weight=0.5, max_weight=5.0)
        # sea is 16x the median frequency: sqrt ratio is 0.25, so it hits the floor.
        self.assertAlmostEqual(weights[0], 0.5, places=9)
        self.assertAlmostEqual(weights[3], 5.0, places=9)  # ship is clipped at the cap
        self.assertLess(weights[0], weights[1])
        self.assertLess(weights[1], weights[2])

    def test_zero_frequency_does_not_explode(self) -> None:
        weights = inverse_frequency_weights([0.5, 0.5, 0.0], max_weight=10.0)
        self.assertEqual(weights[2], 10.0)
        self.assertTrue(np.isfinite(weights).all())

    def test_modes(self) -> None:
        self.assertIsNone(class_weights_for("uniform"))
        self.assertEqual(list(class_weights_for("prior")), [0.5, 2.0, 2.0, 1.0, 1.0])
        computed = class_weights_for("invfreq", frequencies=[1, 1, 1, 1, 1], max_weight=5.0)
        np.testing.assert_allclose(computed, 1.0)
        with self.assertRaises(ValueError):
            class_weights_for("invfreq", frequencies=None)

    def test_all_zero_frequencies_rejected(self) -> None:
        with self.assertRaises(ValueError):
            inverse_frequency_weights([0.0, 0.0])


class ComboLossTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.logits = torch.randn(2, 5, 32, 32, requires_grad=True)
        self.target = torch.zeros(2, 32, 32, dtype=torch.long)
        self.target[0, :8, :8] = 1  # oil
        self.target[1, :6, :12] = 2  # lookalike

    def test_total_is_finite_and_backpropagates(self) -> None:
        criterion = ComboLoss(seg_loss="ce", class_weights=[0.5, 4.0, 4.0, 5.0, 4.0])
        total, parts = criterion(self.logits, self.target)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(set(parts), {"seg", "dice"})
        total.backward()
        self.assertIsNotNone(self.logits.grad)
        self.assertTrue(torch.isfinite(self.logits.grad).all())

    def test_class_weights_change_the_objective(self) -> None:
        target = self.target.clone()
        unweighted, _ = ComboLoss(seg_loss="ce")(self.logits.detach(), target)
        weighted, _ = ComboLoss(seg_loss="ce", class_weights=[0.2, 5.0, 5.0, 5.0, 2.0])(
            self.logits.detach(), target
        )
        self.assertNotAlmostEqual(float(unweighted), float(weighted), places=5)

    def test_dice_weight_zero_matches_pixel_loss(self) -> None:
        without_dice = ComboLoss(seg_loss="ce", dice_weight=0.0)
        total, parts = without_dice(self.logits.detach(), self.target)
        self.assertAlmostEqual(float(total), float(parts["seg"]), places=6)

    def test_focal_and_smoothed_variants_run(self) -> None:
        for criterion in (
            ComboLoss(seg_loss="focal", class_weights=[1, 2, 2, 2, 2], focal_gamma=2.0),
            ComboLoss(seg_loss="ce_smooth", smooth_factor=0.1),
        ):
            total, _ = criterion(self.logits.detach(), self.target)
            self.assertTrue(torch.isfinite(total))

    def test_smoothed_ce_rejects_class_weights(self) -> None:
        with self.assertRaises(ValueError):
            ComboLoss(seg_loss="ce_smooth", class_weights=[1, 1, 1, 1, 1])

    def test_weight_length_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            ComboLoss(class_weights=[1, 1], num_classes=5)

    def test_target_must_be_class_indices(self) -> None:
        with self.assertRaises(ValueError):
            ComboLoss()(self.logits.detach(), self.target.unsqueeze(1).float())

    def test_description_helper(self) -> None:
        self.assertEqual(describe_class_weights(None), "class_weights=uniform")
        self.assertIn("oil", describe_class_weights(np.array([1.0, 2.0]), names=["sea", "oil"]))


if __name__ == "__main__":
    unittest.main()
