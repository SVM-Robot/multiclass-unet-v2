"""Segmentation metrics built on SMP's confusion statistics.

``smp.metrics.get_stats`` counts true/false positives/negatives per image and
class; the formulas here are written out explicitly so the reported numbers have
an unambiguous definition:

* ``imagewise``  - per-class score computed for each image **that contains the
  class**, then averaged (a 2-pixel oil patch counts as much as a 20 000-pixel
  one). Images without the class are excluded from the mean, because scoring
  them 1.0 (the arithmetic value of ``eps/eps``) would let a model that predicts
  nothing collect a large "dice" on a rare class: on the test split oil is absent
  from 284/338 images and look-alike from 196/338, so a model predicting nothing
  would score 0.840 and 0.580 there, i.e. ``focus_dice`` 0.710, without
  segmenting a single pixel;
* ``dataset``    - per-class score computed on the pooled pixel counts (the
  usual benchmark Dice/IoU). False positives on images without the class do
  count here, which is what makes it the honest headline for rare classes.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from segmentation_models_pytorch.metrics import get_stats

from src.config import CLASS_NAMES, FOCUS_CLASSES, METRIC_NOTE, NUM_CLASSES

EPS = 1e-7


@torch.no_grad()
def batch_stats(logits: torch.Tensor, target: torch.Tensor, num_classes: int = NUM_CLASSES):
    """Return ``(tp, fp, fn, tn)``, each ``(N, C)`` int64, from logits ``(N, C, H, W)``."""
    prediction = logits.argmax(dim=1).to(torch.int64)
    target = target.to(torch.int64)
    return get_stats(prediction, target, mode="multiclass", num_classes=num_classes)


def valid_crop(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_hw: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop a padded batch back to the real image size, or pass it through.

    Images are zero-padded to a multiple of 32 so that a batch is rectangular
    (M4D ships 1250x650, which no depth-5 UNet++ accepts). The border is not part
    of the scene and must never reach the loss or a metric, so every consumer
    crops with the ``valid_hw`` the dataset reports. ``None`` = not padded.
    """
    if valid_hw is None:
        return logits, target
    height, width = (int(value) for value in valid_hw[0])
    if (height, width) == tuple(logits.shape[-2:]):
        return logits, target
    if height <= 0 or width <= 0 or height > logits.shape[-2] or width > logits.shape[-1]:
        raise ValueError(f"valid_hw {(height, width)} is outside the tensor shape {tuple(logits.shape[-2:])}")
    return logits[..., :height, :width], target[..., :height, :width]


def _scores(tp, fp, fn, tn, eps: float = EPS):
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    return {"dice": dice, "iou": iou, "precision": precision, "recall": recall, "f1": f1}


def per_image_scores(tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor) -> torch.Tensor:
    """``(N, C)`` dice for every image and class (no zero-division warnings)."""
    tp, fp, fn = tp.to(torch.float64), fp.to(torch.float64), fn.to(torch.float64)
    return (2 * tp + EPS) / (2 * tp + fp + fn + EPS)


def scores_from_stats(
    tp: torch.Tensor,
    fp: torch.Tensor,
    fn: torch.Tensor,
    tn: torch.Tensor,
    class_names: Sequence[str] = CLASS_NAMES,
    focus_classes: Sequence[int] = FOCUS_CLASSES,
    eps: float = EPS,
) -> dict:
    """Aggregate ``(N, C)`` statistics into per-class and summary scores."""
    tp = tp.to(torch.float64)
    fp = fp.to(torch.float64)
    fn = fn.to(torch.float64)
    tn = tn.to(torch.float64)

    imagewise = _scores(tp, fp, fn, tn, eps)
    dataset = _scores(tp.sum(0), fp.sum(0), fn.sum(0), tn.sum(0), eps)

    present = (tp + fn) > 0  # (N, C): the class occurs in the ground truth
    present_count = present.sum(0)
    divisor = present_count.clamp_min(1)

    def imagewise_present(key: str, index: int) -> float:
        """Mean of ``key`` over the images that contain the class (0.0 if none do)."""
        if int(present_count[index]) == 0:
            return 0.0
        values = torch.where(present[:, index], imagewise[key][:, index], torch.zeros_like(tp[:, index]))
        return float(values.sum() / divisor[index])

    per_class = {}
    for index, name in enumerate(class_names):
        pixels = int(tp[:, index].sum() + fn[:, index].sum())
        # A pooled score is eps/eps = 1.0 for a class with no ground-truth pixel
        # (which happens for whole batches); report 0.0 instead so that a caller
        # which forgets to skip the batch cannot be rewarded for it.
        per_class[name] = {
            "dice": imagewise_present("dice", index),
            "iou": imagewise_present("iou", index),
            "precision": imagewise_present("precision", index),
            "recall": imagewise_present("recall", index),
            "f1": imagewise_present("f1", index),
            "dice_dataset": float(dataset["dice"][index]) if pixels > 0 else 0.0,
            "iou_dataset": float(dataset["iou"][index]) if pixels > 0 else 0.0,
            "precision_dataset": float(dataset["precision"][index]) if pixels > 0 else 0.0,
            "recall_dataset": float(dataset["recall"][index]) if pixels > 0 else 0.0,
            "pixels": pixels,
            "images_present": int(present_count[index]),
        }

    # Micro: pool every class and image.
    total_tp, total_fp, total_fn = tp.sum(), fp.sum(), fn.sum()
    micro = _scores(total_tp, total_fp, total_fn, tn.sum(), eps)

    # The headline is the pooled (dataset) score: it is the standard Dice/IoU of the
    # segmentation literature, it punishes false positives on images where the class
    # is absent, and it is stable enough to select checkpoints on. Focus classes that
    # do not occur in the data are left out, so the same definition is meaningful for
    # a single batch and for a whole split; 0.0 means "no focus class at all here"
    # and per-batch callers must skip such steps (see SegLitModule._log_scores).
    focus_names = [class_names[index] for index in focus_classes]
    with_pixels = [per_class[name] for name in focus_names if per_class[name]["pixels"] > 0]
    with_images = [per_class[name] for name in focus_names if per_class[name]["images_present"] > 0]
    scored = [per_class[name] for name in class_names if per_class[name]["pixels"] > 0]

    return {
        "per_class": per_class,
        "focus_dice": float(np.mean([entry["dice_dataset"] for entry in with_pixels]))
        if with_pixels
        else 0.0,
        "focus_dice_present": float(np.mean([entry["dice"] for entry in with_images]))
        if with_images
        else 0.0,
        "focus_iou": float(np.mean([entry["iou_dataset"] for entry in with_pixels]))
        if with_pixels
        else 0.0,
        "macro_dice": float(np.mean([per_class[name]["dice_dataset"] for name in class_names])),
        "macro_dice_present": float(np.mean([per_class[name]["dice"] for name in class_names])),
        # Mean IoU over the classes present in the data: the headline number of the
        # M4D literature (Krestenitis et al. report 65.06 % mIoU on its test split).
        "miou": float(np.mean([entry["iou_dataset"] for entry in scored])) if scored else 0.0,
        "micro_dice": float(micro["dice"]),
        "micro_iou": float(micro["iou"]),
        "num_images": int(tp.shape[0]),
    }


class MetricAccumulator:
    """Collect ``(N, C)`` statistics over an epoch / split."""

    def __init__(self, num_classes: int = NUM_CLASSES, class_names: Sequence[str] = CLASS_NAMES):
        self.num_classes = num_classes
        self.class_names = list(class_names)
        self._parts: list[torch.Tensor] = []

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> dict:
        tp, fp, fn, tn = batch_stats(logits, target, self.num_classes)
        self._parts.append(torch.stack([tp, fp, fn, tn]).cpu())
        return scores_from_stats(tp.cpu(), fp.cpu(), fn.cpu(), tn.cpu(), self.class_names)

    def stats(self):
        if not self._parts:
            raise RuntimeError("MetricAccumulator.update() was never called")
        stacked = torch.cat(self._parts, dim=1)
        return stacked[0], stacked[1], stacked[2], stacked[3]

    def compute(self) -> dict:
        tp, fp, fn, tn = self.stats()
        return scores_from_stats(tp, fp, fn, tn, self.class_names)

    def reset(self) -> None:
        self._parts.clear()


@torch.no_grad()
def pixel_confusion(logits: torch.Tensor, target: torch.Tensor, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """``(C, C)`` pixel confusion matrix, rows = ground truth, columns = prediction."""
    prediction = logits.argmax(dim=1).to(torch.int64).reshape(-1)
    target = target.to(torch.int64).reshape(-1)
    index = target * num_classes + prediction
    counts = torch.bincount(index, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes).numpy()


def format_metrics(metrics: dict, class_names: Sequence[str] = CLASS_NAMES, indent: str = "  ") -> str:
    """One line per class: image-wise score over images containing the class, pooled in brackets."""
    lines = [f"{indent}{METRIC_NOTE}"]
    for name in class_names:
        entry = metrics["per_class"][name]
        lines.append(
            f"{indent}{name:>9}: dice={entry['dice']:.4f} [pooled {entry['dice_dataset']:.4f}] "
            f"iou={entry['iou']:.4f} precision={entry['precision']:.4f} recall={entry['recall']:.4f} "
            f"({entry['images_present']}/{metrics['num_images']} images, {entry['pixels']} px)"
        )
    lines.append(
        f"{indent}SUMMARY: focus_dice={metrics['focus_dice']:.4f} [present-only "
        f"{metrics['focus_dice_present']:.4f}] macro_dice={metrics['macro_dice']:.4f} "
        f"miou={metrics['miou']:.4f} "
        f"micro_dice={metrics['micro_dice']:.4f} micro_iou={metrics['micro_iou']:.4f} "
        f"(n={metrics['num_images']})"
    )
    return "\n".join(lines)


__all__ = [
    "MetricAccumulator",
    "batch_stats",
    "format_metrics",
    "per_image_scores",
    "pixel_confusion",
    "scores_from_stats",
    "valid_crop",
]
