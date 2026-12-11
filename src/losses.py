"""Losses and class weighting.

Objective (default):

    L = CrossEntropy(weight=w) + dice_weight * DiceLoss(mode="multiclass", class_weights=w)

* the cross-entropy term trains every pixel of every class;
* the soft-dice term directly optimises the overlap we report and is
  scale-invariant, which is what keeps the rare classes alive under sea's 84 %
  pixel share;
* ``w`` counteracts the class imbalance (see :func:`inverse_frequency_weights`).

Alternatives that only need a flag to switch:
* ``seg_loss="focal"``     - focal CE (gamma shrinks the easy-sea gradient);
* ``seg_loss="ce_smooth"`` - label-smoothed CE (unweighted, no class support).
"""
from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from segmentation_models_pytorch.losses import DiceLoss, FocalLoss, SoftCrossEntropyLoss

from src.config import NUM_CLASSES

SEG_LOSSES = ("ce", "ce_smooth", "focal")
WEIGHT_MODES = ("invfreq", "uniform", "prior")

# A fixed hand-tuned prior: down-weight sea, up-weight the two rare dark classes.
PRIOR_WEIGHTS = (0.5, 2.0, 2.0, 1.0, 1.0)


def inverse_frequency_weights(
    frequencies: Sequence[float],
    min_weight: float = 0.5,
    max_weight: float = 5.0,
) -> np.ndarray:
    """``clip(sqrt(median_freq / freq), min_weight, max_weight)`` per class.

    The square root damps the extreme ratios and the clip bounds the gradient
    scale: ``ship`` occupies 0.115 % of the pixels and would otherwise receive a
    weight of ~730 relative to sea, which destabilises training.
    """
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if frequencies.ndim != 1 or frequencies.size == 0:
        raise ValueError(f"frequencies must be a non-empty 1-D sequence, got shape {frequencies.shape}")
    if np.any(frequencies < 0):
        raise ValueError("frequencies must be non-negative")
    present = frequencies[frequencies > 0]
    if present.size == 0:
        raise ValueError("all class frequencies are zero")
    median = float(np.median(present))
    weights = np.sqrt(median / np.maximum(frequencies, np.finfo(np.float64).tiny))
    return np.clip(weights, min_weight, max_weight)


def class_weights_for(
    mode: str,
    frequencies: Optional[Sequence[float]] = None,
    num_classes: int = NUM_CLASSES,
    min_weight: float = 0.5,
    max_weight: float = 5.0,
) -> Optional[np.ndarray]:
    """Resolve a ``--class-weights`` mode into a per-class weight vector."""
    if mode == "uniform":
        return None
    if mode == "prior":
        if num_classes > len(PRIOR_WEIGHTS):
            raise ValueError(f"the 'prior' weights only define {len(PRIOR_WEIGHTS)} classes")
        return np.asarray(PRIOR_WEIGHTS[:num_classes], dtype=np.float64)
    if mode == "invfreq":
        if frequencies is None:
            raise ValueError("class_weights='invfreq' requires class frequencies of the training split")
        freqs = np.asarray(frequencies, dtype=np.float64)[:num_classes]
        return inverse_frequency_weights(freqs, min_weight=min_weight, max_weight=max_weight)
    raise ValueError(f"Unknown class-weights mode {mode!r}; choose from {WEIGHT_MODES}")


class ComboLoss(nn.Module):
    """Segmentation loss = per-pixel term + ``dice_weight`` * soft-dice term."""

    def __init__(
        self,
        seg_loss: str = "ce",
        dice_weight: float = 1.0,
        class_weights: Optional[Sequence[float]] = None,
        num_classes: int = NUM_CLASSES,
        smooth_factor: float = 0.05,
        focal_gamma: float = 2.0,
        dice_log_loss: bool = False,
    ):
        super().__init__()
        if seg_loss not in SEG_LOSSES:
            raise ValueError(f"Unknown seg_loss {seg_loss!r}; choose from {SEG_LOSSES}")
        self.seg_loss = seg_loss
        self.dice_weight = float(dice_weight)
        self.num_classes = int(num_classes)

        weights = None
        if class_weights is not None:
            weights = [float(w) for w in class_weights]
            if len(weights) != self.num_classes:
                raise ValueError(f"class_weights has {len(weights)} entries but num_classes={self.num_classes}")

        if seg_loss == "ce":
            self.pixel_criterion = nn.CrossEntropyLoss(weight=None if weights is None else torch.tensor(weights))
        elif seg_loss == "ce_smooth":
            if weights is not None:
                raise ValueError(
                    "seg_loss='ce_smooth' (SMP SoftCrossEntropyLoss) does not support class weights; "
                    "use seg_loss='ce' or 'focal' when --class-weights is not uniform."
                )
            self.pixel_criterion = SoftCrossEntropyLoss(smooth_factor=smooth_factor)
        else:
            self.pixel_criterion = FocalLoss(
                mode="multiclass", gamma=float(focal_gamma), class_weights=weights
            )

        self.dice_criterion = DiceLoss(
            mode="multiclass", class_weights=weights, log_loss=bool(dice_log_loss)
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        """Return ``(total, parts)``; ``parts`` holds the detached terms for logging."""
        if target.dim() != 3:
            raise ValueError(f"target must be (N, H, W) class indices, got shape {tuple(target.shape)}")
        pixel = self.pixel_criterion(logits, target)
        dice = self.dice_criterion(logits, target)
        total = pixel + self.dice_weight * dice
        return total, {"seg": pixel.detach(), "dice": dice.detach()}


def describe_class_weights(weights: Optional[np.ndarray], names: Sequence[str] = ()) -> str:
    if weights is None:
        return "class_weights=uniform"
    return "class_weights=" + " ".join(
        f"{name}={weight:.2f}" for name, weight in zip(names, weights)
    )


def frequencies_to_text(frequencies: Sequence[float], names: Sequence[str] = ()) -> str:
    frequencies = np.asarray(frequencies, dtype=np.float64)
    total = frequencies.sum()
    if total <= 0:
        return "class_frequencies=n/a"
    return "pixel_share=" + " ".join(
        f"{name}={100.0 * freq / total:.3f}%" for name, freq in zip(names, frequencies)
    )


warnings.filterwarnings("ignore", message=".*zero_division.*")
