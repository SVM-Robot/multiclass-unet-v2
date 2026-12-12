"""LightningDataModule over the partitions described by a dataset profile."""
from __future__ import annotations

import random
from typing import Optional

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader

from src.config import DEFAULT_CHANNELS, DatasetProfile
from src.data import PatchDataset, Sample, load_split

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


class SegDataModule(LightningDataModule):
    """Train/val/test loaders for one :class:`DatasetProfile`.

    A partition that has no rows in the manifest does not exist (M4D ships no
    validation split): :meth:`has_split` reports that, and ``val_dataloader``
    returns ``None`` so Lightning skips validation entirely.
    """

    def __init__(
        self,
        profile: DatasetProfile,
        batch_size: int = 8,
        num_workers: int = 8,
        channels: int = DEFAULT_CHANNELS,
        augment: bool = True,
        pin_memory: bool = True,
        seed: int = 42,
        allow_split_mismatch: bool = False,
    ):
        super().__init__()
        self.profile = profile
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.channels = channels
        self.augment = augment
        self.pin_memory = pin_memory
        self.seed = seed
        self.allow_split_mismatch = allow_split_mismatch
        self._samples: dict[str, list[Sample]] = {}

    # ------------------------------------------------------------------ setup
    def setup(self, stage: Optional[str] = None) -> None:
        for split in SPLITS:
            if split not in self._samples:
                self._samples[split] = self._read_split(split)

    def _read_split(self, split: str) -> list[Sample]:
        return load_split(
            self.profile.data_root,
            split,
            manifest_rel=self.profile.manifest_rel,
            expected_sizes=self.profile.split_sizes,
            allow_split_mismatch=self.allow_split_mismatch,
        )

    def samples(self, split: str) -> list[Sample]:
        if split not in self._samples:
            self._samples[split] = self._read_split(split)
        return self._samples[split]

    def has_split(self, split: str) -> bool:
        """True when the manifest defines ``split`` (i.e. it has at least one row)."""
        return bool(self.samples(split))

    def split_sizes(self) -> dict[str, int]:
        return {split: len(self.samples(split)) for split in SPLITS}

    # -------------------------------------------------------------- loaders
    def _loader(self, split: str, shuffle: bool) -> DataLoader:
        samples = self.samples(split)
        if not samples:
            raise ValueError(f"dataset {self.profile.name!r} has no {split!r} split (see {self.profile.manifest_rel})")
        dataset = PatchDataset(
            samples,
            profile=self.profile,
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

    def val_dataloader(self) -> Optional[DataLoader]:
        return self._loader("val", shuffle=False) if self.has_split("val") else None

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", shuffle=False)

    # ---------------------------------------------------------------- helpers
    @property
    def in_channels(self) -> int:
        return self.channels
