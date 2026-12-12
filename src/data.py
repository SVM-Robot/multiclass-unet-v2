"""Dataset access for the oil-spill benchmarks (``peru`` and ``m4d``).

On disk both datasets are laid out the same way:

    <root>/images/<id>.tif|.jpg         8-bit patches, VV replicated in 3 channels
    <root>/labels_1d/<id>.png           class ids 0..4
    <root>/manifests/*.tsv              authoritative image/mask pairing + split

Splits are never re-derived here: they are read from the manifest so the
benchmark partitions (incident-separated for peru) stay intact. Everything that
differs between the datasets - normalisation constants, padding target, expected
split sizes - comes from a :class:`src.config.DatasetProfile`.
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
from PIL import Image
from rasterio.errors import NotGeoreferencedWarning
from torch.utils.data import Dataset

from src.config import CLASS_NAMES, DEFAULT_CHANNELS, NUM_CLASSES, DatasetProfile

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

REQUIRED_MANIFEST_COLUMNS = ("split", "image_path", "label_path")
#: Formats Pillow decodes more reliably than the GDAL build behind rasterio (M4D ships JPEG).
JPEG_SUFFIXES = (".jpg", ".jpeg")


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
    manifest_rel: str | Path = "manifests/patch_manifest.tsv",
    expected_sizes: dict[str, int] | None = None,
    allow_split_mismatch: bool = False,
) -> list[Sample]:
    """Return the manifest rows of ``split`` with absolute image/mask paths.

    A split with no rows at all yields ``[]`` - M4D ships no validation split, so
    callers probe for one. A split that has rows is checked against
    ``expected_sizes`` unless ``allow_split_mismatch`` is set.
    """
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

    expected = None if allow_split_mismatch else (expected_sizes or {}).get(split)
    if not samples:
        # A partition the dataset does not declare is simply absent (M4D has no val);
        # a partition it does declare must be complete, even when it is empty.
        if expected is None:
            return []
        raise ValueError(f"No samples for split {split!r} in {manifest} (expected {expected})")

    absent = [str(path) for sample in samples for path in (sample.image_path, sample.label_path) if not path.is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} files referenced by {manifest} are missing, e.g. {absent[:3]}")

    if expected is not None and len(samples) != expected:
        raise ValueError(
            f"Split {split!r} has {len(samples)} samples but the predefined benchmark has {expected}. "
            "Pass --allow-split-mismatch if you intentionally point at another dataset version."
        )
    return samples


def read_band(path: str | Path) -> np.ndarray:
    """Read the first band as ``(H, W) uint8`` (Pillow for JPEG, GDAL otherwise)."""
    path = Path(path)
    if path.suffix.lower() in JPEG_SUFFIXES:
        with Image.open(path) as image:
            return np.asarray(image.convert("L"), dtype=np.uint8)
    with rasterio.open(path) as src:
        return src.read(1)


def read_bands(path: str | Path) -> np.ndarray:
    """Read every band as ``(C, H, W) uint8`` (used to verify channel redundancy)."""
    path = Path(path)
    if path.suffix.lower() in JPEG_SUFFIXES:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
    with rasterio.open(path) as src:
        return src.read()


def normalize_image(image: np.ndarray, mean: float, std: float) -> np.ndarray:
    """``(x / 255 - mean) / std`` with the constants of the dataset profile."""
    return (image.astype(np.float32) / 255.0 - mean) / std


def pad_image(image: np.ndarray, pad_to: tuple[int, int] | None) -> np.ndarray:
    """Zero-pad ``(H, W[, C])`` to ``pad_to`` (bottom/right); no-op when it fits."""
    if pad_to is None:
        return image
    height, width = pad_to
    if image.shape[0] > height or image.shape[1] > width:
        raise ValueError(f"image {image.shape[:2]} does not fit the padding target {pad_to}")
    if image.shape[:2] == (height, width):
        return image
    out = np.zeros((height, width) + image.shape[2:], dtype=image.dtype)
    out[: image.shape[0], : image.shape[1]] = image
    return out


def to_tensor(
    image: np.ndarray,
    profile: DatasetProfile,
    channels: int = DEFAULT_CHANNELS,
) -> torch.Tensor:
    """Normalise, pad to ``profile.pad_to`` and replicate to ``(channels, H, W)``.

    The padding is applied to the *normalised* map, so the border holds the value
    0.0, i.e. the mean intensity of the dataset: the least artificial choice for the
    border, since it is the value the encoder's normalisation statistics expect.
    :func:`src.metrics.valid_crop` removes it again before anything is scored.
    """
    padded = pad_image(normalize_image(image, profile.norm_mean, profile.norm_std), profile.pad_to)
    stacked = np.repeat(padded[None], channels, axis=0)
    return torch.from_numpy(np.ascontiguousarray(stacked))


def load_mask(path: str | Path) -> np.ndarray:
    """Read a label PNG as ``(H, W) int64`` with class ids validated."""
    mask = read_band(path)
    mask = mask.astype(np.int64)
    if mask.min() < 0 or mask.max() >= NUM_CLASSES:
        raise ValueError(f"{path}: mask values must be in [0, {NUM_CLASSES - 1}], got {mask.min()}..{mask.max()}")
    return mask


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

    A non-square patch can only be flipped and turned by 180 degrees: 90 degree
    rotations would swap its edges and no longer fit the fixed padded input shape
    (``DatasetProfile.pad_to``, e.g. M4D's 650x1250). Both the image and the mask
    always get the same transform, so they stay aligned.

    ``rng=None`` draws from numpy's global RNG, which the data module seeds once
    per worker (and which advances with every item), so the augmentation differs
    between workers and between epochs.
    """
    square = image.shape[0] == image.shape[1]
    k = _randint(rng, 0, 4) if square else 2 * _randint(rng, 0, 2)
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


class PatchDataset(Dataset):
    """Patches with ``(channels, H, W) float32`` images and ``(H, W) int64`` masks.

    Images are padded to ``profile.pad_to`` so a batch is rectangular; the returned
    ``valid_hw`` is the size before padding, which the training/evaluation steps use
    to crop the model output back to the real image (see ``src.metrics.valid_crop``).
    """

    def __init__(
        self,
        samples: Sequence[Sample],
        profile: DatasetProfile,
        channels: int = DEFAULT_CHANNELS,
        augment: bool = False,
    ):
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        self.samples = list(samples)
        self.profile = profile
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

        height, width = image.shape
        return {
            "image": to_tensor(image, self.profile, self.channels),
            "mask": torch.from_numpy(np.ascontiguousarray(pad_image(mask, self.profile.pad_to))),
            "valid_hw": torch.tensor([height, width], dtype=torch.int64),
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
    "PatchDataset",
    "augment_pair",
    "channels_are_redundant",
    "class_pixel_counts",
    "images_with_class",
    "load_mask",
    "load_split",
    "normalize_image",
    "pad_image",
    "read_band",
    "read_bands",
    "to_tensor",
]
