"""Tests for the data module: split wiring, augmentation policy and batching."""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.config import get_profile
from src.datamodule import SegDataModule
from tests.test_data import MANIFEST_HEADER, write_raster

PERU = get_profile("peru")


def build_root(directory: Path) -> Path:
    rng = np.random.default_rng(0)
    for name in ("a", "b", "c", "d"):
        write_raster(directory / f"images/{name}.tif", rng.integers(0, 255, (3, 32, 32), dtype=np.uint8))
        mask = np.zeros((1, 32, 32), dtype=np.uint8)
        write_raster(directory / f"labels_1d/{name}.png", mask)
    manifest = directory / "manifests/patch_manifest.tsv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        MANIFEST_HEADER
        + "train\timages/a.tif\tlabels_1d/a.png\tscene_a\n"
        + "train\timages/b.tif\tlabels_1d/b.png\tscene_b\n"
        + "val\timages/c.tif\tlabels_1d/c.png\tscene_c\n"
        + "test\timages/d.tif\tlabels_1d/d.png\tscene_d\n"
    )
    return directory


class DataModuleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = build_root(Path(self._tmp.name))
        self.module = SegDataModule(
            profile=replace(PERU, data_root=self.root),
            batch_size=2,
            num_workers=0,
            channels=1,
            augment=True,
            pin_memory=False,
            seed=0,
            allow_split_mismatch=True,
        )
        self.module.setup()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_split_sizes_and_in_channels(self) -> None:
        self.assertEqual(len(self.module.samples("train")), 2)
        self.assertEqual(len(self.module.samples("val")), 1)
        self.assertEqual(len(self.module.samples("test")), 1)
        self.assertEqual(self.module.in_channels, 1)

    def test_batch_shapes_and_loader_order(self) -> None:
        batch = next(iter(self.module.train_dataloader()))
        self.assertEqual(tuple(batch["image"].shape), (2, 1, 32, 32))
        self.assertEqual(batch["image"].dtype, torch.float32)
        self.assertEqual(tuple(batch["mask"].shape), (2, 32, 32))
        self.assertEqual(batch["mask"].dtype, torch.int64)

    def test_validation_is_not_augmented(self) -> None:
        from src.data import read_band

        item = self.module.samples("val")[0]
        original = read_band(item.image_path)
        val_batch = next(iter(self.module.val_dataloader()))
        expected = (original.astype(np.float32) / 255.0 - PERU.norm_mean) / PERU.norm_std
        np.testing.assert_allclose(val_batch["image"][0, 0].numpy(), expected, rtol=1e-5, atol=1e-6)

    def test_train_augmentation_follows_the_global_rng(self) -> None:
        dataset = self.module.train_dataloader().dataset
        variants = set()
        for seed in range(8):
            np.random.seed(seed)
            variants.add(dataset[0]["image"].numpy().tobytes())
        self.assertGreater(len(variants), 1)

        np.random.seed(3)
        first = dataset[0]["image"].numpy()
        np.random.seed(3)
        np.testing.assert_array_equal(first, dataset[0]["image"].numpy())

    def test_worker_seeding_differs_per_worker(self) -> None:
        from src.datamodule import seed_worker

        torch.manual_seed(0)
        seed_worker(0)
        first = np.random.random()
        seed_worker(1)
        self.assertNotAlmostEqual(first, float(np.random.random()))

    def test_three_channel_option(self) -> None:
        module = SegDataModule(
            profile=replace(PERU, data_root=self.root),
            batch_size=1,
            num_workers=0,
            channels=3,
            pin_memory=False,
            allow_split_mismatch=True,
        )
        batch = next(iter(module.val_dataloader()))
        self.assertEqual(tuple(batch["image"].shape), (1, 3, 32, 32))

    def test_split_mismatch_guard(self) -> None:
        with self.assertRaises(ValueError):
            SegDataModule(profile=replace(PERU, data_root=self.root), num_workers=0).setup()

    def test_absent_val_split_disables_validation(self) -> None:
        """A manifest with only train+test (M4D) has no validation to run."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        rng = np.random.default_rng(1)
        for name in ("a", "d"):
            write_raster(root / f"images/{name}.tif", rng.integers(0, 255, (3, 32, 32), dtype=np.uint8))
            write_raster(root / f"labels_1d/{name}.png", np.zeros((1, 32, 32), dtype=np.uint8))
        manifest = root / "manifests/patch_manifest.tsv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            MANIFEST_HEADER
            + "train\timages/a.tif\tlabels_1d/a.png\tscene_a\n"
            + "test\timages/d.tif\tlabels_1d/d.png\tscene_d\n"
        )
        module = SegDataModule(profile=replace(PERU, data_root=root), num_workers=0, allow_split_mismatch=True)
        module.setup()
        self.assertFalse(module.has_split("val"))
        self.assertIsNone(module.val_dataloader())
        self.assertEqual(module.split_sizes(), {"train": 1, "val": 0, "test": 1})
        with self.assertRaises(ValueError):
            module.loader("val")


if __name__ == "__main__":
    unittest.main()
