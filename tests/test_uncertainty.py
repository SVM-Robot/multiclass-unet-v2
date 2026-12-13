"""Tests for the uncertainty and region analysis (no torch needed)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import CLASS_NAMES
from src import uncertainty

SEA, OIL, LOOKALIKE, SHIP, LAND = range(5)


def make_probs(classes: np.ndarray, *, confidence: float = 0.9, num_classes: int = 5) -> np.ndarray:
    """A (C, H, W) probability array whose argmax is ``classes``."""
    classes = np.asarray(classes)
    probs = np.full((num_classes,) + classes.shape, (1.0 - confidence) / (num_classes - 1), dtype=np.float32)
    np.put_along_axis(probs, classes[None], confidence, axis=0)
    return probs


def sea_scene(shape=(10, 10)) -> np.ndarray:
    return np.full(shape, SEA, dtype=np.int64)


def set_pixel(probs: np.ndarray, y: int, x: int, distribution: list[float]) -> None:
    """Write a full class distribution at one pixel (which must sum to 1)."""
    assert abs(sum(distribution) - 1.0) < 1e-6
    probs[:, y, x] = np.asarray(distribution, dtype=np.float32)


class ProbabilityTests(unittest.TestCase):
    def test_entropy_of_a_certain_pixel_is_zero(self) -> None:
        probs = make_probs(np.full((4, 4), OIL), confidence=1.0)
        np.testing.assert_allclose(uncertainty.entropy(probs), 0.0, atol=1e-6)
        np.testing.assert_allclose(uncertainty.normalized_entropy(probs), 0.0, atol=1e-6)
        np.testing.assert_allclose(uncertainty.margin(probs), 1.0, atol=1e-6)

    def test_entropy_of_a_uniform_pixel_is_log_classes(self) -> None:
        probs = np.full((5, 3, 3), 0.2, dtype=np.float32)
        np.testing.assert_allclose(uncertainty.entropy(probs), np.log(5.0), atol=1e-6)
        np.testing.assert_allclose(uncertainty.normalized_entropy(probs), 1.0, atol=1e-6)
        np.testing.assert_allclose(uncertainty.margin(probs), 0.0, atol=1e-6)

    def test_softmax_matches_the_definition(self) -> None:
        logits = np.array([[[2.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]], [[0.0, -1.0]]], dtype=np.float32)
        probs = uncertainty.softmax_probs(logits)
        np.testing.assert_allclose(probs.sum(0), 1.0, atol=1e-6)
        self.assertTrue(np.all(uncertainty.predicted_class(probs) == np.array([[SEA, SEA]])))

    def test_check_probs_rejects_a_bad_shape_or_unnormalised_classes(self) -> None:
        with self.assertRaises(ValueError):
            uncertainty.check_probs(np.zeros((5, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            uncertainty.check_probs(np.full((5, 4, 4), 0.1, dtype=np.float32))

    def test_categorize_separates_confidence_from_correctness(self) -> None:
        target = sea_scene((4, 4))
        probs = make_probs(target, confidence=1.0)
        # all sea, high margin: confidently wrong
        set_pixel(probs, 0, 0, [0.05, 0.9, 0.0, 0.0, 0.05])
        # land edges out sea, small margin: ambiguous and wrong
        set_pixel(probs, 0, 1, [0.3, 0.05, 0.1, 0.1, 0.45])  # margin 0.15
        # sea keeps the argmax on a spread-out distribution: ambiguous but right
        set_pixel(probs, 0, 2, [0.3, 0.2, 0.2, 0.05, 0.25])

        categories = uncertainty.categorize(probs, target)

        self.assertEqual(categories[0, 0], 3)
        self.assertEqual(categories[0, 1], 2)
        self.assertEqual(categories[0, 2], 1)
        self.assertEqual(categories[1, 1], 0)
        counts = uncertainty.category_counts(categories)
        self.assertEqual(sum(counts.values()), 16)
        self.assertEqual(counts["wrong_confident"], 1)
        self.assertEqual(counts["wrong_ambiguous"], 1)
        self.assertEqual(counts["correct_ambiguous"], 1)
        self.assertEqual(counts["correct_confident"], 13)

    def test_categorize_checks_the_target_shape(self) -> None:
        with self.assertRaises(ValueError):
            uncertainty.categorize(make_probs(sea_scene((4, 4))), np.zeros((3, 3), dtype=np.int64))

    def test_class_pixel_summary_is_nan_for_an_absent_class(self) -> None:
        probs = make_probs(sea_scene((4, 4)))
        summary = uncertainty.class_pixel_summary(probs, sea_scene((4, 4)), OIL, "oil")
        self.assertTrue(all(value != value for value in summary.values()))  # every value is nan

    def test_class_pixel_summary_counts_the_truth_pixels_of_the_class(self) -> None:
        target = sea_scene((4, 4))
        target[1:3, 1:3] = OIL
        probs = make_probs(target, confidence=1.0)
        set_pixel(probs, 1, 1, [0.7, 0.1, 0.15, 0.03, 0.02])  # read as sea

        summary = uncertainty.class_pixel_summary(probs, target, OIL, "oil")

        self.assertEqual(summary["oil_px"], 4)
        self.assertEqual(summary["oil_wrong_px"], 1)
        self.assertEqual(summary["oil_frac_wrong"], 0.25)
        self.assertGreater(summary["oil_entropy_max"], summary["oil_entropy_mean"])

    def test_pixel_summary_reports_the_confident_wrong_share(self) -> None:
        target = sea_scene((4, 4))
        probs = make_probs(target, confidence=1.0)
        set_pixel(probs, 0, 0, [0.05, 0.9, 0.0, 0.0, 0.05])

        summary = uncertainty.pixel_summary(probs, target)

        self.assertEqual(summary["pixels"], 16)
        self.assertAlmostEqual(summary["frac_wrong"], 1 / 16, places=9)
        self.assertAlmostEqual(summary["frac_confident_wrong"], 1 / 16, places=9)


class ComponentTests(unittest.TestCase):
    def test_empty_mask(self) -> None:
        labels, count = uncertainty.label_components(np.zeros((4, 4), dtype=bool))
        self.assertEqual(count, 0)
        self.assertFalse(labels.any())

    def test_two_separate_objects(self) -> None:
        mask = np.zeros((5, 5), dtype=bool)
        mask[0, 0] = True
        mask[4, 4] = True
        labels, count = uncertainty.label_components(mask)
        self.assertEqual(count, 2)
        self.assertNotEqual(labels[0, 0], labels[4, 4])

    def test_connectivity_decides_whether_a_diagonal_touch_joins(self) -> None:
        mask = np.zeros((2, 2), dtype=bool)
        mask[0, 0] = True
        mask[1, 1] = True
        self.assertEqual(uncertainty.label_components(mask, connectivity=8)[1], 1)
        self.assertEqual(uncertainty.label_components(mask, connectivity=4)[1], 2)

    def test_a_diagonal_bridge_merges_two_runs_of_the_same_object(self) -> None:
        # The classic failure of "merge runs that overlap this row only": with
        # 8-connectivity the two arms belong to one object.
        mask = np.zeros((3, 5), dtype=bool)
        mask[0, 0:2] = True
        mask[1, 1] = True
        mask[2, 2:4] = True
        labels, count = uncertainty.label_components(mask, connectivity=8)
        self.assertEqual(count, 1)
        self.assertTrue((labels[labels > 0] == 1).all())

    def test_a_u_shaped_object_is_one_component(self) -> None:
        mask = np.zeros((5, 5), dtype=bool)
        mask[0, :] = True
        mask[:, 0] = True
        mask[:, 4] = True
        self.assertEqual(uncertainty.label_components(mask)[1], 1)

    def test_matches_scipy_when_scipy_is_available(self) -> None:
        try:
            from scipy import ndimage
        except ImportError:  # the light notebook environment has no scipy
            self.skipTest("scipy is not installed")
        rng = np.random.default_rng(0)
        for shape in ((7, 9), (40, 40), (125, 60)):
            for density in (0.05, 0.3, 0.6):
                mask = rng.random(shape) < density
                for connectivity in (4, 8):
                    labels, count = uncertainty.label_components(mask, connectivity)
                    structure = np.ones((3, 3), dtype=int) if connectivity == 8 else None
                    reference, reference_count = ndimage.label(
                        mask, structure=structure if structure is None else structure
                    )
                    self.assertEqual(count, reference_count, f"{shape} d={density} c={connectivity}")
                    self.assertEqual(labels.max(), reference.max())

    def test_erosion_and_the_boundary_ring_of_a_block(self) -> None:
        mask = np.zeros((6, 6), dtype=bool)
        mask[1:5, 1:5] = True
        self.assertEqual(uncertainty.erode(mask, 1).sum(), 4)
        self.assertEqual(uncertainty.boundary_ring(mask, 1).sum(), 12)
        bands = uncertainty.depth_bands(mask, max_depth=3)
        self.assertEqual([int(band.sum()) for band in bands], [12, 4, 0, 0])

    def test_border_touching_objects_are_not_eroded_from_the_image_edge(self) -> None:
        # Outside the crop counts as foreground, so a full mask touching the edge
        # keeps its border pixels instead of shrinking away from two sides.
        self.assertEqual(uncertainty.erode(np.ones((4, 4), dtype=bool), 1).sum(), 16)


class ObjectTests(unittest.TestCase):
    def synthetic(self) -> tuple[np.ndarray, np.ndarray]:
        """A 4x4 oil block on sea, with the block's boundary confidently misread.

        Built from a class map, not by editing single channels: a probability array
        that does not sum to one is not a probability array, and `check_probs`
        rejects it on purpose.
        """
        target = sea_scene((10, 10))
        target[2:6, 2:6] = OIL
        misread = target.copy()
        misread[uncertainty.boundary_ring(target == OIL, 1)] = LOOKALIKE
        return make_probs(misread, confidence=0.99), target

    def test_object_table_aggregations(self) -> None:
        labels = np.array([[1, 1], [2, 0]], dtype=np.int32)
        rows = uncertainty.object_table(
            labels,
            2,
            fields={"value": np.array([[1.0, 3.0], [10.0, 0.0]]), "total": np.array([[1.0, 3.0], [10.0, 0.0]])},
            aggregations={"total": "sum"},
        )
        by_label = {row["label"]: row for row in rows}
        self.assertEqual(by_label[1]["area_px"], 2)
        self.assertEqual(by_label[1]["value"], 2.0)
        self.assertEqual(by_label[1]["total"], 4.0)
        self.assertEqual(by_label[2]["area_px"], 1)
        self.assertEqual(rows[0]["label"], 1)  # sorted by area, largest first

    def test_region_rows_separate_boundary_from_interior_error(self) -> None:
        probs, target = self.synthetic()
        rows = uncertainty.region_rows(
            probs,
            target,
            mask=target == OIL,
            source="truth",
            channel_index=OIL,
            class_index=OIL,
            class_name="oil",
            min_area=1,
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["area_px"], 16)
        self.assertEqual(row["boundary_wrong_rate"], 1.0)
        self.assertEqual(row["interior_wrong_rate"], 0.0)
        self.assertEqual(row["wrong_frac"], 12 / 16)
        self.assertAlmostEqual(row["class_confidence"], (12 * 0.0025 + 4 * 0.99) / 16, places=5)

    def test_region_rows_skip_speckle_below_min_area(self) -> None:
        probs, target = self.synthetic()
        rows = uncertainty.region_rows(
            probs, target, mask=target == OIL, source="truth", channel_index=OIL,
            class_index=OIL, class_name="oil", min_area=17,
        )
        self.assertEqual(rows, [])

    def test_object_matches_pairs_the_overlapping_objects(self) -> None:
        target = sea_scene((12, 12))
        target[2:6, 2:6] = OIL
        target[8:10, 8:10] = OIL  # never predicted: a miss
        prediction = sea_scene((12, 12))
        prediction[3:7, 2:6] = OIL  # 60% IoU with the first object

        matches = uncertainty.object_matches(target, prediction, OIL)

        self.assertIn(("truth", 1), matches)
        self.assertIn(("pred", 1), matches)
        self.assertAlmostEqual(matches[("truth", 1)][1], 12 / 20, places=6)
        self.assertNotIn(("truth", 2), matches)

    def test_surroundings_contrast_of_a_bright_block(self) -> None:
        image = np.full((12, 12), 40, dtype=np.uint8)
        image[4:8, 4:8] = 200
        mask = np.zeros((12, 12), dtype=bool)
        mask[4:8, 4:8] = True
        stats = uncertainty.surroundings_contrast(image, mask)
        self.assertEqual(stats["object_mean"], 200.0)
        self.assertEqual(stats["surrounding_mean"], 40.0)
        self.assertAlmostEqual(stats["contrast"], 1.0, places=6)  # the full intensity range

    def test_a_region_can_be_seen_as_a_prediction_that_is_mostly_not_there(self) -> None:
        """A look-alike blob that swallowed sea exists only on the prediction side."""
        target = sea_scene((10, 10))
        target[2:4, 2:4] = LOOKALIKE
        swelled = target.copy()
        swelled[2:8, 2:8] = LOOKALIKE  # the prediction swallows the sea around it
        probs = make_probs(swelled, confidence=0.99)
        prediction = uncertainty.predicted_class(probs)

        truth_rows = uncertainty.region_rows(
            probs, target, mask=target == LOOKALIKE, source="truth", channel_index=LOOKALIKE,
            class_index=LOOKALIKE, class_name="lookalike", min_area=1,
        )
        pred_rows = uncertainty.region_rows(
            probs, target, mask=prediction == LOOKALIKE, source="pred", channel_index=LOOKALIKE,
            class_index=LOOKALIKE, class_name="lookalike", min_area=1,
        )

        self.assertEqual(truth_rows[0]["area_px"], 4)
        self.assertEqual(pred_rows[0]["area_px"], 36)
        self.assertAlmostEqual(pred_rows[0]["wrong_frac"], 32 / 36, places=6)
        matches = uncertainty.object_matches(target, prediction, LOOKALIKE)
        self.assertAlmostEqual(matches[("truth", 1)][1], 4 / 36, places=6)


class ObjectSummaryTests(unittest.TestCase):
    def rows(self) -> list[dict]:
        return [
            {
                "sample_id": "a", "class_name": "oil", "source": "truth", "area_px": 100, "matched": True,
                "wrong_frac": 0.5, "ambiguous_frac": 0.5, "confident_wrong_frac": 0.25, "entropy_mean": 0.4,
                "boundary_px": 40, "boundary_wrong_rate": 1.0, "interior_px": 60, "interior_wrong_rate": 0.0,
                "matched_iou": 0.7,
            },
            {
                "sample_id": "b", "class_name": "oil", "source": "truth", "area_px": 300, "matched": False,
                "wrong_frac": 0.0, "ambiguous_frac": 0.0, "confident_wrong_frac": 0.0, "entropy_mean": 0.1,
                "boundary_px": 60, "boundary_wrong_rate": 0.5, "interior_px": 240, "interior_wrong_rate": 0.0,
                "matched_iou": float("nan"),
            },
            {
                "sample_id": "b", "class_name": "lookalike", "source": "pred", "area_px": 1200, "matched": True,
                "wrong_frac": 0.6, "ambiguous_frac": 0.1, "confident_wrong_frac": 0.5, "entropy_mean": 0.3,
                "boundary_px": 100, "boundary_wrong_rate": 0.9, "interior_px": 1100, "interior_wrong_rate": 0.5,
                "matched_iou": 0.2,
            },
        ]

    def test_weighted_rates_use_the_object_area_not_the_object_count(self) -> None:
        summary = uncertainty.object_summary(self.rows())
        truth = summary["classes"]["oil"]["truth"]
        self.assertEqual(truth["objects"], 2)
        self.assertEqual(truth["area_px"], 400)
        self.assertEqual(truth["unmatched"], 1)
        self.assertAlmostEqual(truth["wrong_frac_weighted"], 0.125, places=9)
        # weighted over boundary pixels: (1.0*40 + 0.5*60) / 100
        self.assertAlmostEqual(truth["boundary_wrong_rate"], 0.7, places=9)
        self.assertAlmostEqual(truth["interior_wrong_rate"], 0.0, places=9)

    def test_area_bins_split_the_objects(self) -> None:
        summary = uncertainty.object_summary(self.rows())
        bands = summary["area_bins"]["oil"]
        self.assertEqual([band["objects"] for band in bands], [1, 1])  # 100 px, then 300 px
        self.assertEqual(bands[0]["wrong_frac_weighted"], 0.5)

    def test_worst_objects_are_the_confidently_wrong_predictions(self) -> None:
        summary = uncertainty.object_summary(self.rows())
        worst = summary["worst_objects"][0]
        self.assertEqual(worst["class_name"], "lookalike")
        self.assertEqual(worst["confident_wrong_px"], 600)

    def test_rows_to_csv_keeps_the_column_order(self) -> None:
        import csv

        with tempfile.TemporaryDirectory() as directory:
            path = uncertainty.rows_to_csv(self.rows(), Path(directory) / "objects.csv")
            with open(path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, list(self.rows()[0]))
                self.assertEqual(len(list(reader)), 3)


class PayloadTests(unittest.TestCase):
    def test_float16_round_trip(self) -> None:
        probs, target = ObjectTests().synthetic()
        with tempfile.TemporaryDirectory() as directory:
            path = uncertainty.save_payload(
                Path(directory) / "sample.npz", probs=probs, target=target, image=np.zeros((10, 10), np.uint8)
            )
            payload = uncertainty.load_payload(path)
            self.assertEqual(payload[uncertainty.PAYLOAD_PROBS].shape, (5, 10, 10))
            self.assertTrue(np.allclose(payload[uncertainty.PAYLOAD_PROBS], probs, atol=1e-3))
            self.assertEqual(payload[uncertainty.PAYLOAD_TARGET].dtype, np.uint8)
            self.assertIn(uncertainty.PAYLOAD_IMAGE, payload)
            without = uncertainty.load_payload(path, with_image=False)
            self.assertNotIn(uncertainty.PAYLOAD_IMAGE, without)

    def test_uint8_payload_keeps_the_categories(self) -> None:
        probs, target = ObjectTests().synthetic()
        with tempfile.TemporaryDirectory() as directory:
            path = uncertainty.save_payload(
                Path(directory) / "sample.npz", probs=probs, target=target, prob_dtype="uint8"
            )
            loaded = uncertainty.load_payload(path)
            self.assertEqual(
                (uncertainty.categorize(loaded[uncertainty.PAYLOAD_PROBS], target)
                 == uncertainty.categorize(probs, target)).all(),
                True,
            )

    def test_meta_round_trip_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            uncertainty.write_meta(directory, {"class_names": list(CLASS_NAMES), "num_classes": 5})
            self.assertEqual(uncertainty.read_meta(directory)["num_classes"], 5)
            with self.assertRaises(FileNotFoundError):
                uncertainty.read_meta(Path(directory) / "absent")


class SampleAnalysisTests(unittest.TestCase):
    def analysis(self) -> dict:
        probs, target = ObjectTests().synthetic()
        payload = {
            uncertainty.PAYLOAD_PROBS: probs,
            uncertainty.PAYLOAD_TARGET: target,
            uncertainty.PAYLOAD_IMAGE: np.full((10, 10), 60, dtype=np.uint8),
        }
        return uncertainty.analyze_sample(
            payload, class_names=CLASS_NAMES, sample_id="sample", min_area=1, focus_classes=(OIL, LOOKALIKE)
        )

    def test_analysis_exposes_maps_counts_and_objects(self) -> None:
        analysis = self.analysis()
        self.assertEqual(analysis["entropy"].shape, (10, 10))
        self.assertEqual(analysis["categories"].shape, (10, 10))
        self.assertEqual(analysis["pixels"]["pixels"], 100)
        self.assertEqual(analysis["per_class"]["oil"]["oil_px"], 16)
        self.assertTrue(all(v != v for v in analysis["per_class"]["lookalike"].values()))
        sources = {(row["source"], row["class_name"]) for row in analysis["objects"]}
        self.assertIn(("truth", "oil"), sources)
        self.assertTrue(all(row["sample_id"] == "sample" for row in analysis["objects"]))

    def test_aggregate_pixels_recomputes_the_fractions_from_the_counts(self) -> None:
        analysis = self.analysis()
        totals = uncertainty.aggregate_pixels([analysis, analysis])

        self.assertEqual(totals["samples"], 2)
        self.assertEqual(totals["pixels"], 200)
        # Two copies of one sample must double the counts and leave the rates alone.
        self.assertEqual(totals["wrong_confident"], 2 * analysis["pixels"]["wrong_confident"])
        self.assertAlmostEqual(totals["frac_wrong"], analysis["pixels"]["frac_wrong"], places=9)
        self.assertAlmostEqual(totals["frac_ambiguous"], analysis["pixels"]["frac_ambiguous"], places=9)
        self.assertAlmostEqual(totals["frac_confident_wrong"], analysis["pixels"]["frac_confident_wrong"], places=9)

    def test_analyze_sample_rejects_mismatched_channel_ids(self) -> None:
        probs, target = ObjectTests().synthetic()
        payload = {uncertainty.PAYLOAD_PROBS: probs, uncertainty.PAYLOAD_TARGET: target}
        with self.assertRaises(ValueError):
            uncertainty.analyze_sample(payload, class_names=CLASS_NAMES, channel_class_ids=[0, 1])


if __name__ == "__main__":
    unittest.main()
