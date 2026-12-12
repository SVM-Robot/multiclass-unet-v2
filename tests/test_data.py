"""Tests for manifest parsing, patch loading and augmentation."""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image

from src.config import get_profile
from src.data import (
    PatchDataset,
    augment_pair,
    channels_are_redundant,
    images_with_class,
    load_mask,
    load_split,
    normalize_image,
    pad_image,
    read_band,
    to_tensor,
)

PERU = get_profile("peru")
M4D = get_profile("m4d")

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

    def test_absent_split_versus_incomplete_split(self) -> None:
        # M4D ships no validation split, so a partition the profile does not declare
        # is simply empty...
        self.assertEqual(load_split(self.root, "val", expected_sizes=None), [])
        # ...but one the profile does declare must be there in full.
        with self.assertRaises(ValueError):
            load_split(self.root, "val", expected_sizes={"val": 3})


class TransformTests(unittest.TestCase):
    def test_normalisation_bounds(self) -> None:
        raw = np.array([[0, 127, 255]], dtype=np.uint8)
        for profile in (PERU, M4D):
            normalized = normalize_image(raw, profile.norm_mean, profile.norm_std)
            self.assertAlmostEqual(float(normalized.min()), (0.0 - profile.norm_mean) / profile.norm_std, places=6)
            self.assertAlmostEqual(float(normalized.max()), (1.0 - profile.norm_mean) / profile.norm_std, places=6)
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

    def test_non_square_patches_keep_their_shape_and_alignment(self) -> None:
        # M4D is 650x1250: a 90 degree rotation would swap the edges and break the
        # fixed padded input shape, so only flips and 180 degree turns are allowed.
        image = np.arange(60, dtype=np.uint8).reshape(6, 10)
        mask = np.zeros((6, 10), dtype=np.int64)
        mask[0, 0] = 1
        for seed in range(25):
            aug_image, aug_mask = augment_pair(image, mask, np.random.default_rng(seed))
            self.assertEqual(aug_image.shape, image.shape)
            self.assertEqual(aug_mask.shape, mask.shape)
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
        return PatchDataset(load_split(root, "train", expected_sizes=None), PERU, channels=channels)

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


class PaddingAndProfileTests(unittest.TestCase):
    """The M4D path: 1250x650 must be padded to a multiple of 32 and read via Pillow."""

    def test_pad_image_pads_the_border_with_zero(self) -> None:
        image = np.ones((650, 1250), dtype=np.uint8)
        padded = pad_image(image, (672, 1280))
        self.assertEqual(padded.shape, (672, 1280))
        self.assertTrue((padded[650:, :] == 0).all())
        self.assertTrue((padded[:, 1250:] == 0).all())
        self.assertTrue((padded[:650, :1250] == 1).all())
        self.assertTrue(np.array_equal(pad_image(image, None), image))
        self.assertTrue(np.array_equal(pad_image(image, (650, 1250)), image))

    def test_pad_image_rejects_a_target_that_is_too_small(self) -> None:
        with self.assertRaises(ValueError):
            pad_image(np.zeros((7, 7), dtype=np.uint8), (4, 4))

    def test_to_tensor_follows_the_profile(self) -> None:
        raw = np.full((650, 1250), 255, dtype=np.uint8)
        tensor = to_tensor(raw, M4D, channels=1)
        self.assertEqual(tuple(tensor.shape), (1, 672, 1280))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertAlmostEqual(float(tensor[0, 0, 0]), (1.0 - M4D.norm_mean) / M4D.norm_std, places=5)
        # The border is padded in normalised space, i.e. with the dataset mean intensity.
        self.assertAlmostEqual(float(tensor[0, -1, -1]), 0.0, places=6)
        self.assertTrue((tensor[0, 650:, :] == 0).all())
        self.assertTrue((tensor[0, :, 1250:] == 0).all())
        # The peru profile pads nothing.
        self.assertEqual(tuple(to_tensor(raw[:512, :512], PERU, channels=3).shape), (3, 512, 512))

    def test_jpeg_patches_are_read_and_padded(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        image = np.full((60, 100), 200, dtype=np.uint8)
        image[:10, :10] = 0
        path = root / "images/a.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(path, quality=95)
        mask = np.zeros((1, 60, 100), dtype=np.uint8)
        mask[0, 10:20, 10:20] = 1
        write_raster(root / "labels_1d/a.png", mask)
        manifest = root / "manifests/m4d_patch_manifest.tsv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(MANIFEST_HEADER + "train\timages/a.jpg\tlabels_1d/a.png\tscene_a\n")

        band = read_band(path)
        self.assertEqual(band.shape, (60, 100))
        self.assertEqual(band.dtype, np.uint8)
        self.assertTrue(channels_are_redundant([path]))
        # JPEG is lossy, so only "close to the original" can be asserted.
        self.assertLess(float(np.abs(band.astype(int) - image.astype(int)).mean()), 5.0)

        profile = replace(M4D, pad_to=(64, 128))
        samples = load_split(root, "train", "manifests/m4d_patch_manifest.tsv")
        item = PatchDataset(samples, profile, channels=1)[0]
        self.assertEqual(tuple(item["image"].shape), (1, 64, 128))
        self.assertEqual(tuple(item["mask"].shape), (64, 128))
        self.assertEqual(tuple(int(value) for value in item["valid_hw"]), (60, 100))

        # ...and it stays that shape with augmentation on, whatever the draw is.
        augmented = PatchDataset(samples, profile, channels=1, augment=True)
        for _ in range(10):
            item = augmented[0]
            self.assertEqual(tuple(item["image"].shape), (1, 64, 128))
            self.assertEqual(tuple(item["mask"].shape), (64, 128))
            self.assertEqual(tuple(int(value) for value in item["valid_hw"]), (60, 100))


@unittest.skipUnless(PERU.data_root.is_dir(), f"dataset not available at {PERU.data_root}")
class RealDatasetTests(unittest.TestCase):
    """Checks that need the actual dataset (skipped when it is absent)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = {split: load_split(PERU.data_root, split) for split in ("train", "val", "test")}

    def test_predefined_split_sizes(self) -> None:
        for split, expected in PERU.split_sizes.items():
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
