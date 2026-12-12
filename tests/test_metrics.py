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
    valid_crop,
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
        for name in ("sea", "oil", "lookalike"):
            self.assertAlmostEqual(metrics["per_class"][name]["dice"], 1.0, places=5)
            self.assertAlmostEqual(metrics["per_class"][name]["iou"], 1.0, places=5)
        # ship and land never occur, so they are not scored at all
        self.assertEqual(metrics["per_class"]["ship"]["images_present"], 0)
        self.assertEqual(metrics["per_class"]["ship"]["dice"], 0.0)
        self.assertEqual(metrics["per_class"]["ship"]["dice_dataset"], 0.0)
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
        self.assertLess(metrics["per_class"]["oil"]["dice_dataset"], 1e-6)
        self.assertTrue(np.isfinite(metrics["focus_dice"]))

    def test_class_without_ground_truth_gains_nothing(self) -> None:
        """A class that does not occur must not be scored, in either convention.

        Scoring it 1.0 is what a naive ``eps/eps`` gives; on the test split that
        hands 0.580 (look-alike, absent from 196/338 images) and 0.840 (oil,
        absent from 284/338) to a model that predicts nothing at all.
        """
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        logits = one_hot_logits(target)  # perfect sea, nothing else
        metrics = scores_from_stats(*batch_stats(logits, target))
        ship = metrics["per_class"]["ship"]
        self.assertEqual(ship["dice"], 0.0)
        self.assertEqual(ship["dice_dataset"], 0.0)
        self.assertEqual(ship["images_present"], 0)
        self.assertEqual(ship["pixels"], 0)

    def test_pooled_score_punishes_false_positives_on_absent_images(self) -> None:
        """Spraying a class over images that do not contain it must cost pooled dice."""
        target = torch.zeros(2, 4, 4, dtype=torch.long)
        target[0, :, :] = 1  # image 0 is all oil, image 1 is all sea
        predicted = torch.zeros(2, 4, 4, dtype=torch.long)
        predicted[:, :, :] = 1  # oil predicted everywhere
        metrics = scores_from_stats(*batch_stats(one_hot_logits(predicted), target))
        oil = metrics["per_class"]["oil"]
        self.assertAlmostEqual(oil["dice"], 1.0, places=6)  # found all of it
        self.assertAlmostEqual(oil["dice_dataset"], 2 * 16 / (2 * 16 + 16), places=6)  # but pays for image 1
        self.assertLess(oil["dice_dataset"], oil["dice"])

    def test_focus_dice_averages_the_focus_classes_present(self) -> None:
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        target[0, 0, 0] = 1  # oil only, no look-alike
        metrics = scores_from_stats(*batch_stats(one_hot_logits(target), target))
        oil = metrics["per_class"]["oil"]["dice_dataset"]
        self.assertAlmostEqual(oil, 1.0, places=6)
        # look-alike is absent from the batch, so focus dice is the oil score
        # alone rather than an average with the absent class.
        self.assertAlmostEqual(metrics["focus_dice"], oil, places=6)
        self.assertAlmostEqual(metrics["focus_dice_present"], 1.0, places=6)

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
        self.assertEqual(metrics["per_class"]["ship"]["images_present"], 0)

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
        self.assertIn("miou", text)

    def test_miou_is_the_mean_pooled_iou_of_the_present_classes(self) -> None:
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        target[0, 0, 0] = 1
        metrics = scores_from_stats(*batch_stats(one_hot_logits(target), target))
        expected = np.mean(
            [
                metrics["per_class"][name]["iou_dataset"]
                for name in CLASS_NAMES
                if metrics["per_class"][name]["pixels"] > 0
            ]
        )
        self.assertAlmostEqual(metrics["miou"], float(expected), places=9)


class ValidCropTests(unittest.TestCase):
    """Padding is a batching detail; it must never reach a metric."""

    def test_crop_removes_the_padding(self) -> None:
        logits = torch.zeros(2, 5, 8, 8)
        target = torch.zeros(2, 8, 8, dtype=torch.long)
        cropped_logits, cropped_target = valid_crop(logits, target, torch.tensor([[6, 7], [6, 7]]))
        self.assertEqual(tuple(cropped_logits.shape), (2, 5, 6, 7))
        self.assertEqual(tuple(cropped_target.shape), (2, 6, 7))

    def test_padding_cannot_change_a_score(self) -> None:
        target = torch.zeros(1, 6, 7, dtype=torch.long)
        target[0, :2, :2] = 1
        logits = one_hot_logits(target)
        padded_logits = torch.zeros(1, 5, 8, 8)
        padded_logits[..., :6, :7] = logits
        padded_logits[..., 6:, :] = 3.0  # confidently wrong on the border
        padded_logits[..., :, 7:] = 3.0
        padded_target = torch.zeros(1, 8, 8, dtype=torch.long)
        padded_target[..., :6, :7] = target

        clean = scores_from_stats(*batch_stats(logits, target))
        cropped = scores_from_stats(*batch_stats(*valid_crop(padded_logits, padded_target, torch.tensor([[6, 7]]))))
        for key in ("focus_dice", "miou", "micro_dice", "macro_dice", "focus_dice_present"):
            self.assertAlmostEqual(cropped[key], clean[key], places=9)
        self.assertAlmostEqual(
            cropped["per_class"]["oil"]["dice_dataset"], clean["per_class"]["oil"]["dice_dataset"], places=9
        )

    def test_a_missing_or_full_size_valid_hw_is_a_no_op(self) -> None:
        logits = torch.zeros(1, 5, 8, 8)
        target = torch.zeros(1, 8, 8, dtype=torch.long)
        for valid_hw in (None, torch.tensor([[8, 8]])):
            cropped_logits, cropped_target = valid_crop(logits, target, valid_hw)
            self.assertIs(cropped_logits, logits)
            self.assertIs(cropped_target, target)

    def test_valid_hw_outside_the_tensor_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            valid_crop(torch.zeros(1, 5, 8, 8), torch.zeros(1, 8, 8, dtype=torch.long), torch.tensor([[9, 8]]))


if __name__ == "__main__":
    unittest.main()
