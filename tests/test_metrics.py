"""Tests for the metric definitions."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from src.config import CLASS_NAMES
from src.metrics import (
    MetricAccumulator,
    batch_stats,
    format_metrics,
    pixel_confusion,
    scores_from_stats,
)


def one_hot_logits(class_map: torch.Tensor, num_classes: int = 5, scale: float = 10.0) -> torch.Tensor:
    """Logits that argmax to ``class_map``."""
    return torch.nn.functional.one_hot(class_map, num_classes).permute(0, 3, 1, 2).float() * scale


class StatsTests(unittest.TestCase):
    def test_perfect_prediction_scores_one(self) -> None:
        target = torch.zeros(2, 8, 8, dtype=torch.long)
        target[0, 2:4, 2:4] = 1
        target[1, 0:2, 0:2] = 2
        logits = one_hot_logits(target)
        tp, fp, fn, tn = batch_stats(logits, target)
        metrics = scores_from_stats(tp, fp, fn, tn)
        for name in CLASS_NAMES:
            self.assertAlmostEqual(metrics["per_class"][name]["dice"], 1.0, places=5)
            self.assertAlmostEqual(metrics["per_class"][name]["iou"], 1.0, places=5)
        self.assertAlmostEqual(metrics["micro_dice"], 1.0, places=5)
        self.assertAlmostEqual(metrics["focus_dice"], 1.0, places=5)

    def test_hand_computed_two_class_case(self) -> None:
        # 2x2 image: truth = [sea, oil / sea, sea], prediction = [sea, sea / oil, sea]
        target = torch.zeros(1, 2, 2, dtype=torch.long)
        target[0, 0, 1] = 1
        predicted = torch.zeros(1, 2, 2, dtype=torch.long)
        predicted[0, 1, 0] = 1
        tp, fp, fn, tn = batch_stats(one_hot_logits(predicted), target)
        self.assertEqual(int(tp[0, 1]), 0)  # no oil predicted where oil exists
        self.assertEqual(int(fp[0, 1]), 1)
        self.assertEqual(int(fn[0, 1]), 1)
        dice_oil = 2 * 0 / (2 * 0 + 1 + 1)
        self.assertAlmostEqual(scores_from_stats(tp, fp, fn, tn)["per_class"]["oil"]["dice"], dice_oil, places=6)

    def test_missed_class_scores_near_zero_not_nan(self) -> None:
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        target[0, 0, 0] = 1
        logits = one_hot_logits(torch.zeros(1, 4, 4, dtype=torch.long))  # predicts sea everywhere
        tp, fp, fn, tn = batch_stats(logits, target)
        metrics = scores_from_stats(tp, fp, fn, tn)
        # tp = 0, fp = 0, fn = 1 -> eps / (1 + eps) instead of a 0/0 nan
        self.assertLess(metrics["per_class"]["oil"]["dice"], 1e-6)
        self.assertTrue(np.isfinite(metrics["focus_dice"]))

    def test_absent_and_unpredicted_class_scores_one(self) -> None:
        """Nothing to find and nothing predicted is a perfect score by construction."""
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        logits = one_hot_logits(target)
        metrics = scores_from_stats(*batch_stats(logits, target))
        self.assertAlmostEqual(metrics["per_class"]["ship"]["dice"], 1.0, places=6)

    def test_imagewise_average_differs_from_dataset_pooling(self) -> None:
        # Image 0: a single oil pixel that is missed (dice 0). Image 1: all oil, predicted perfectly (dice 1).
        target = torch.zeros(2, 8, 8, dtype=torch.long)
        target[0, 0, 0] = 1
        target[1, :, :] = 1
        predicted = torch.zeros(2, 8, 8, dtype=torch.long)
        predicted[1, :, :] = 1
        tp, fp, fn, tn = batch_stats(one_hot_logits(predicted), target)
        metrics = scores_from_stats(tp, fp, fn, tn)
        self.assertAlmostEqual(metrics["per_class"]["oil"]["dice"], 0.5, places=6)  # (0 + 1) / 2
        pooled = 2 * 64 / (2 * 64 + 0 + 1)  # the miss is noise once the pixels are pooled
        self.assertAlmostEqual(metrics["per_class"]["oil"]["dice_dataset"], pooled, places=6)

    def test_confusion_matrix_layout(self) -> None:
        target = torch.zeros(1, 2, 2, dtype=torch.long)
        target[0, 0, 0] = 1  # oil at (0, 0)
        predicted = torch.zeros(1, 2, 2, dtype=torch.long)
        predicted[0, 1, 1] = 2  # lookalike at (1, 1), which is sea in the target
        confusion = pixel_confusion(one_hot_logits(predicted), target)
        self.assertEqual(confusion.shape, (5, 5))
        self.assertEqual(int(confusion[1, 0]), 1)  # truth oil -> predicted sea
        self.assertEqual(int(confusion[0, 2]), 1)  # truth sea -> predicted lookalike
        self.assertEqual(int(confusion[0, 0]), 2)  # truth sea -> predicted sea
        self.assertEqual(int(confusion.sum()), 4)

    def test_accumulator_equals_single_call(self) -> None:
        target = torch.zeros(3, 8, 8, dtype=torch.long)
        target[1, :2, :2] = 1
        logits = one_hot_logits(target)
        accumulator = MetricAccumulator()
        for index in range(3):
            accumulator.update(logits[index : index + 1], target[index : index + 1])
        chunked = accumulator.compute()
        tp, fp, fn, tn = batch_stats(logits, target)
        whole = scores_from_stats(tp, fp, fn, tn)
        self.assertAlmostEqual(chunked["per_class"]["oil"]["dice"], whole["per_class"]["oil"]["dice"], places=9)
        self.assertAlmostEqual(chunked["micro_dice"], whole["micro_dice"], places=9)

    def test_formatting_mentions_every_class(self) -> None:
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        logits = one_hot_logits(target)
        text = format_metrics(scores_from_stats(*batch_stats(logits, target)))
        for name in CLASS_NAMES:
            self.assertIn(name, text)
        self.assertIn("focus_dice", text)


if __name__ == "__main__":
    unittest.main()
