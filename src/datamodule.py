"""LightningDataModule over the predefined train/val/test partitions."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader

from src.config import DEFAULT_CHANNELS, EXPECTED_SPLIT_SIZES
from src.data import PeruPatchDataset, Sample, load_split

SPLITS = ("train", "val", "test")


def seed_worker(worker_id: int) -> None:
    """Give every dataloader worker its own numpy/random stream.

    PyTorch seeds ``torch`` per worker, but the augmentation draws from numpy;
    without this every worker would replay the identical transform sequence.
    """
    base = torch.initial_seed()
    seed = (base + worker_id) % (2**32)
    np.random.seed(seed)
    random.seed(seed)


class PeruDataModule(LightningDataModule):
    def __init__(
        self,
        data_root: str | Path,
        batch_size: int = 8,
        num_workers: int = 8,
        channels: int = DEFAULT_CHANNELS,
        augment: bool = True,
        pin_memory: bool = True,
        seed: int = 42,
        manifest_rel: str | Path | None = None,
        allow_split_mismatch: bool = False,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.channels = channels
        self.augment = augment
        self.pin_memory = pin_memory
        self.seed = seed
        self.manifest_rel = manifest_rel
        self.allow_split_mismatch = allow_split_mismatch
        self._samples: dict[str, list[Sample]] = {}

    # ------------------------------------------------------------------ setup
    def setup(self, stage: Optional[str] = None) -> None:
        for split in SPLITS:
            if split not in self._samples:
                self._samples[split] = self._read_split(split)

    def _read_split(self, split: str) -> list[Sample]:
        kwargs = {} if self.manifest_rel is None else {"manifest_rel": self.manifest_rel}
        return load_split(
            self.data_root,
            split,
            expected_sizes=None if self.allow_split_mismatch else EXPECTED_SPLIT_SIZES,
            **kwargs,
        )

    def samples(self, split: str) -> list[Sample]:
        if split not in self._samples:
            self._samples[split] = self._read_split(split)
        return self._samples[split]

    # -------------------------------------------------------------- loaders
    def _loader(self, split: str, shuffle: bool) -> DataLoader:
        dataset = PeruPatchDataset(
            self.samples(split),
            channels=self.channels,
            augment=self.augment and split == "train",
        )
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=generator,
        )

    def loader(self, split: str, shuffle: bool = False) -> DataLoader:
        """Public accessor used by standalone evaluation."""
        return self._loader(split, shuffle=shuffle)

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", shuffle=False)

    # ---------------------------------------------------------------- helpers
    @property
    def in_channels(self) -> int:
        return self.channels
