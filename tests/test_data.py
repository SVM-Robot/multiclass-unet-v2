"""Tests for manifest parsing, patch loading and augmentation."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import torch

from src.config import DATA_ROOT, EXPECTED_SPLIT_SIZES, NORM_MEAN, NORM_STD
from src.data import (
    PeruPatchDataset,
    augment_pair,
    channels_are_redundant,
    images_with_class,
    load_mask,
    load_split,
    normalize_image,
)

MANIFEST_HEADER = "split\timage_path\tlabel_path\tscene_id\n"


def write_raster(path: Path, array: np.ndarray) -> None:
    """Write a small test raster; ``.png`` gets the PNG driver like the real masks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count, height, width = array.shape
    driver = "PNG" if path.suffix.lower() == ".png" else "GTiff"
    with rasterio.open(
        path, "w", driver=driver, height=height, width=width, count=count, dtype="uint8"
    ) as dst:
        dst.write(array)


class ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_raster(self.root / "images/a.tif", np.zeros((3, 8, 8), dtype=np.uint8))
        write_raster(self.root / "images/b.tif", np.zeros((3, 8, 8), dtype=np.uint8))
        write_raster(self.root / "labels_1d/a.png", np.zeros((1, 8, 8), dtype=np.uint8))
        write_raster(self.root / "labels_1d/b.png", np.zeros((1, 8, 8), dtype=np.uint8))
        manifest = self.root / "manifests/patch_manifest.tsv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            MANIFEST_HEADER
            + "train\timages/a.tif\tlabels_1d/a.png\tscene_a\n"
            + "test\timages/b.tif\tlabels_1d/b.png\tscene_b\n"
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_split_filtering_and_paths(self) -> None:
        samples = load_split(self.root, "train", expected_sizes=None)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].scene_id, "scene_a")
        self.assertTrue(samples[0].image_path.is_file())
        self.assertTrue(samples[0].label_path.is_file())
        self.assertEqual(samples[0].sample_id, "a")

    def test_count_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_split(self.root, "train", expected_sizes={"train": 999})

    def test_missing_file_is_reported(self) -> None:
        (self.root / "images/a.tif").unlink()
        with self.assertRaises(FileNotFoundError):
            load_split(self.root, "train", expected_sizes=None)

    def test_unknown_split_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_split(self.root, "nope", expected_sizes=None)


class TransformTests(unittest.TestCase):
    def test_normalisation_bounds(self) -> None:
        raw = np.array([[0, 127, 255]], dtype=np.uint8)
        normalized = normalize_image(raw)
        self.assertAlmostEqual(float(normalized.min()), (0 / 255 - NORM_MEAN) / NORM_STD, places=6)
        self.assertAlmostEqual(float(normalized.max()), (255 / 255 - NORM_MEAN) / NORM_STD, places=6)
        self.assertEqual(normalized.dtype, np.float32)

    def test_augmentation_keeps_mask_alignment(self) -> None:
        image = np.arange(25, dtype=np.uint8).reshape(5, 5)
        mask = np.zeros((5, 5), dtype=np.int64)
        mask[0, 0] = 1
        rng = np.random.default_rng(0)
        for _ in range(20):
            aug_image, aug_mask = augment_pair(image, mask, rng)
            self.assertEqual(aug_image.shape, image.shape)
            self.assertEqual(aug_mask.shape, mask.shape)
            # The single marked pixel must still sit on the pixel that held value 0.
            location = np.argwhere(aug_mask == 1)
            self.assertEqual(len(location), 1)
            row, column = location[0]
            self.assertEqual(int(aug_image[row, column]), 0)

    def test_augmentation_is_deterministic_for_a_seed(self) -> None:
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        mask = np.zeros((8, 8), dtype=np.int64)
        first = augment_pair(image, mask, np.random.default_rng(7))
        second = augment_pair(image, mask, np.random.default_rng(7))
        self.assertTrue(np.array_equal(first[0], second[0]))
        self.assertTrue(np.array_equal(first[1], second[1]))

    def test_augmentation_falls_back_to_global_rng(self) -> None:
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        mask = np.zeros((8, 8), dtype=np.int64)
        np.random.seed(11)
        first_image, first_mask = augment_pair(image, mask)
        np.random.seed(11)
        second_image, second_mask = augment_pair(image, mask)
        self.assertTrue(np.array_equal(first_image, second_image))
        self.assertTrue(np.array_equal(first_mask, second_mask))


class DatasetTests(unittest.TestCase):
    def _dataset(self, channels: int):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        rng = np.random.default_rng(0)
        write_raster(root / "images/a.tif", rng.integers(0, 255, (3, 16, 16), dtype=np.uint8))
        mask = np.zeros((1, 16, 16), dtype=np.uint8)
        mask[0, :4, :4] = 1
        mask[0, 4:8, :4] = 2
        write_raster(root / "labels_1d/a.png", mask)
        manifest = root / "manifests/patch_manifest.tsv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(MANIFEST_HEADER + "train\timages/a.tif\tlabels_1d/a.png\tscene_a\n")
        return PeruPatchDataset(load_split(root, "train", expected_sizes=None), channels=channels)

    def test_single_channel_patch(self) -> None:
        item = self._dataset(1)[0]
        self.assertEqual(tuple(item["image"].shape), (1, 16, 16))
        self.assertEqual(item["image"].dtype, torch.float32)
        self.assertEqual(tuple(item["mask"].shape), (16, 16))
        self.assertEqual(item["mask"].dtype, torch.int64)
        self.assertEqual(sorted(set(item["mask"].flatten().tolist())), [0, 1, 2])

    def test_three_channel_patch_is_replicated(self) -> None:
        item = self._dataset(3)[0]
        self.assertEqual(tuple(item["image"].shape), (3, 16, 16))
        self.assertTrue(item["image"][0].equal(item["image"][1]))
        self.assertTrue(item["image"][0].equal(item["image"][2]))

    def test_mask_loading_rejects_out_of_range_ids(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "bad.png"
        write_raster(path, np.full((1, 4, 4), 9, dtype=np.uint8))
        with self.assertRaises(ValueError):
            load_mask(path)


@unittest.skipUnless(DATA_ROOT.is_dir(), f"dataset not available at {DATA_ROOT}")
class RealDatasetTests(unittest.TestCase):
    """Checks that need the actual dataset (skipped when it is absent)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = {split: load_split(DATA_ROOT, split) for split in ("train", "val", "test")}

    def test_predefined_split_sizes(self) -> None:
        for split, expected in EXPECTED_SPLIT_SIZES.items():
            self.assertEqual(len(self.samples[split]), expected)

    def test_stored_channels_are_identical(self) -> None:
        paths = [sample.image_path for sample in self.samples["train"][:5]]
        self.assertTrue(channels_are_redundant(paths))

    def test_masks_use_the_documented_class_ids(self) -> None:
        for sample in self.samples["test"][:5]:
            mask = load_mask(sample.label_path)
            self.assertGreaterEqual(mask.min(), 0)
            self.assertLessEqual(mask.max(), 4)

    def test_class_presence_counts(self) -> None:
        present = images_with_class(self.samples["test"])
        self.assertEqual(present[0], len(self.samples["test"]))  # sea is everywhere
        self.assertGreater(present[2], present[1])  # lookalike is more frequent than oil in test


if __name__ == "__main__":
    unittest.main()
