"""Dataset access for the Peruvian coastal Sentinel-1 oil-spill benchmark.

The dataset lives on disk as

    <root>/images/<scene_patch>.tif         512x512 uint8, 3 identical VV channels
    <root>/labels_1d/<scene>_mask1d_<n>.png 512x512 uint8, class ids 0..4
    <root>/manifests/patch_manifest.tsv     authoritative image/mask pairing + split

Splits are never re-derived here: they are read from the manifest so the
incident-separated benchmark partitions stay intact.
"""
from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import rasterio
import torch
from rasterio.errors import NotGeoreferencedWarning
from torch.utils.data import Dataset

from src.config import (
    CLASS_NAMES,
    EXPECTED_SPLIT_SIZES,
    MANIFEST_REL,
    NORM_MEAN,
    NORM_STD,
    NUM_CLASSES,
)

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

REQUIRED_MANIFEST_COLUMNS = ("split", "image_path", "label_path")


@dataclass(frozen=True)
class Sample:
    """One image/mask pair plus the identifiers needed for reporting."""

    image_path: Path
    label_path: Path
    scene_id: str
    split: str

    @property
    def sample_id(self) -> str:
        return self.image_path.stem

    @property
    def mask_id(self) -> str:
        return self.label_path.stem


def load_split(
    data_root: str | Path,
    split: str,
    manifest_rel: str | Path = MANIFEST_REL,
    expected_sizes: dict[str, int] | None = EXPECTED_SPLIT_SIZES,
) -> list[Sample]:
    """Return the manifest rows of ``split`` with absolute image/mask paths."""
    root = Path(data_root)
    manifest = root / manifest_rel
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest}. Point --data-root at the dataset root "
            f"(the directory containing {Path(manifest_rel).parent})."
        )

    samples: list[Sample] = []
    with open(manifest, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = set(REQUIRED_MANIFEST_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{manifest} is missing columns: {sorted(missing)}")
        for row in reader:
            if row["split"] != split:
                continue
            samples.append(
                Sample(
                    image_path=root / row["image_path"],
                    label_path=root / row["label_path"],
                    scene_id=row.get("scene_id", ""),
                    split=split,
                )
            )

    if not samples:
        raise ValueError(f"No samples for split {split!r} in {manifest}")

    absent = [str(path) for sample in samples for path in (sample.image_path, sample.label_path) if not path.is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} files referenced by {manifest} are missing, e.g. {absent[:3]}")

    if expected_sizes is not None and split in expected_sizes:
        expected = expected_sizes[split]
        if len(samples) != expected:
            raise ValueError(
                f"Split {split!r} has {len(samples)} samples but the predefined benchmark has {expected}. "
                "Pass --allow-split-mismatch if you intentionally point at another dataset version."
            )
    return samples


def read_band(path: str | Path) -> np.ndarray:
    """Read the first raster band as ``(H, W) uint8``."""
    with rasterio.open(path) as src:
        band = src.read(1)
    return band


def read_bands(path: str | Path) -> np.ndarray:
    """Read every band as ``(C, H, W) uint8`` (used to verify channel redundancy)."""
    with rasterio.open(path) as src:
        return src.read()


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Apply the normalisation documented in the dataset ``info.md``."""
    return (image.astype(np.float32) / 255.0 - NORM_MEAN) / NORM_STD


def load_mask(path: str | Path) -> np.ndarray:
    """Read a label PNG as ``(H, W) int64`` with class ids validated."""
    mask = read_band(path)
    mask = mask.astype(np.int64)
    if mask.min() < 0 or mask.max() >= NUM_CLASSES:
        raise ValueError(f"{path}: mask values must be in [0, {NUM_CLASSES - 1}], got {mask.min()}..{mask.max()}")
    return mask


def denormalize_image(image: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_image`, returned as ``float`` in ``[0, 1]`` for display."""
    return np.clip(image * NORM_STD + NORM_MEAN, 0.0, 1.0)


def channels_are_redundant(paths: Sequence[str | Path]) -> bool:
    """True when every file stores the same values in all of its bands."""
    for path in paths:
        bands = read_bands(path)
        if bands.shape[0] < 2:
            continue
        if not np.array_equal(bands[0], bands[1]) or not np.array_equal(bands[0], bands[-1]):
            return False
    return True


def _randint(rng: np.random.Generator | None, low: int, high: int) -> int:
    return int(rng.integers(low, high)) if rng is not None else int(np.random.randint(low, high))


def _rand(rng: np.random.Generator | None) -> float:
    return float(rng.random()) if rng is not None else float(np.random.random())


def augment_pair(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Geometric augmentation only.

    Photometric transforms are deliberately excluded: the 8-bit values are
    calibrated SAR intensities, and brightness/contrast jitter would destroy
    the radiometric meaning that separates oil from look-alikes.

    ``rng=None`` draws from numpy's global RNG, which the data module seeds once
    per worker (and which advances with every item), so the augmentation differs
    between workers and between epochs.
    """
    k = _randint(rng, 0, 4)
    if k:
        image = np.rot90(image, k)
        mask = np.rot90(mask, k)
    if _rand(rng) < 0.5:
        image = image[:, ::-1]
        mask = mask[:, ::-1]
    if _rand(rng) < 0.5:
        image = image[::-1, :]
        mask = mask[::-1, :]
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class PeruPatchDataset(Dataset):
    """512x512 patches with ``(channels, H, W) float32`` images and ``(H, W) int64`` masks."""

    def __init__(
        self,
        samples: Sequence[Sample],
        channels: int = 1,
        augment: bool = False,
    ):
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        self.samples = list(samples)
        self.channels = channels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = read_band(sample.image_path)
        mask = load_mask(sample.label_path)

        if self.augment:
            image, mask = augment_pair(image, mask)

        normalized = normalize_image(image)
        stacked = np.repeat(normalized[None], self.channels, axis=0)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(stacked)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)),
            "index": index,
        }


def class_pixel_counts(samples: Iterable[Sample], num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Total number of pixels of each class over ``samples``."""
    counts = np.zeros(num_classes, dtype=np.int64)
    for sample in samples:
        counts += np.bincount(load_mask(sample.label_path).ravel(), minlength=num_classes)[:num_classes]
    return counts


def images_with_class(samples: Iterable[Sample], num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Number of images containing at least one pixel of each class."""
    present = np.zeros(num_classes, dtype=np.int64)
    for sample in samples:
        counts = np.bincount(load_mask(sample.label_path).ravel(), minlength=num_classes)[:num_classes]
        present += (counts > 0).astype(np.int64)
    return present


__all__ = [
    "CLASS_NAMES",
    "Sample",
    "PeruPatchDataset",
    "augment_pair",
    "channels_are_redundant",
    "class_pixel_counts",
    "denormalize_image",
    "images_with_class",
    "load_mask",
    "load_split",
    "normalize_image",
    "read_band",
    "read_bands",
]
