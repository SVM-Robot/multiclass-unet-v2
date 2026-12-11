"""Segmentation metrics built on SMP's confusion statistics.

``smp.metrics.get_stats`` counts true/false positives/negatives per image and
class; the formulas here are written out explicitly so the reported numbers have
an unambiguous definition:

* ``imagewise``  - per-class score computed for each image, then averaged
  (a 2-pixel oil patch counts as much as a 20 000-pixel one);
* ``dataset``    - per-class score computed on the pooled pixel counts.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from segmentation_models_pytorch.metrics import get_stats

from src.config import CLASS_NAMES, FOCUS_CLASSES, NUM_CLASSES

EPS = 1e-7


@torch.no_grad()
def batch_stats(logits: torch.Tensor, target: torch.Tensor, num_classes: int = NUM_CLASSES):
    """Return ``(tp, fp, fn, tn)``, each ``(N, C)`` int64, from logits ``(N, C, H, W)``."""
    prediction = logits.argmax(dim=1).to(torch.int64)
    target = target.to(torch.int64)
    return get_stats(prediction, target, mode="multiclass", num_classes=num_classes)


def _scores(tp, fp, fn, tn, eps: float = EPS):
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    return {"dice": dice, "iou": iou, "precision": precision, "recall": recall, "f1": f1}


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

    per_class = {
        name: {
            "dice": float(imagewise["dice"][:, index].mean()),
            "iou": float(imagewise["iou"][:, index].mean()),
            "precision": float(imagewise["precision"][:, index].mean()),
            "recall": float(imagewise["recall"][:, index].mean()),
            "f1": float(imagewise["f1"][:, index].mean()),
            "dice_dataset": float(dataset["dice"][index]),
            "iou_dataset": float(dataset["iou"][index]),
            "pixels": int(tp[:, index].sum() + fn[:, index].sum()),
            "images_present": int((tp[:, index] + fn[:, index] > 0).sum()),
        }
        for index, name in enumerate(class_names)
    }

    # Micro: pool every class and image.
    total_tp, total_fp, total_fn = tp.sum(), fp.sum(), fn.sum()
    micro = _scores(total_tp, total_fp, total_fn, tn.sum(), eps)

    focus_dice = float(np.mean([per_class[class_names[index]]["dice"] for index in focus_classes]))
    focus_iou = float(np.mean([per_class[class_names[index]]["iou"] for index in focus_classes]))

    return {
        "per_class": per_class,
        "focus_dice": focus_dice,
        "focus_iou": focus_iou,
        "macro_dice": float(np.mean([per_class[name]["dice"] for name in class_names])),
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
    lines = []
    for name in class_names:
        entry = metrics["per_class"][name]
        lines.append(
            f"{indent}{name:>9}: dice={entry['dice']:.4f} iou={entry['iou']:.4f} "
            f"precision={entry['precision']:.4f} recall={entry['recall']:.4f} "
            f"({entry['images_present']}/{metrics['num_images']} images, {entry['pixels']} px)"
        )
    lines.append(
        f"{indent}SUMMARY: focus_dice={metrics['focus_dice']:.4f} macro_dice={metrics['macro_dice']:.4f} "
        f"micro_dice={metrics['micro_dice']:.4f} micro_iou={metrics['micro_iou']:.4f} "
        f"(n={metrics['num_images']})"
    )
    return "\n".join(lines)


__all__ = [
    "MetricAccumulator",
    "batch_stats",
    "format_metrics",
    "pixel_confusion",
    "scores_from_stats",
]
