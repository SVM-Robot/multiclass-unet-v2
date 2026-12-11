"""Colorisation and figures shared by ``evaluate.py`` and the results notebook."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.config import CLASS_NAMES, FOCUS_CLASSES

# sea, oil, lookalike, ship, land
PALETTE = np.array(
    [
        [45, 52, 64],
        [214, 39, 40],
        [255, 127, 14],
        [0, 200, 255],
        [44, 160, 44],
    ],
    dtype=np.uint8,
)

ERROR_COLORS = {
    "tp": np.array([0, 170, 0], dtype=np.uint8),
    "fp": np.array([230, 0, 0], dtype=np.uint8),
    "fn": np.array([0, 120, 255], dtype=np.uint8),
    "tn": np.array([25, 25, 25], dtype=np.uint8),
}


def colorize(mask: np.ndarray) -> np.ndarray:
    """Map an integer class map to RGB using :data:`PALETTE`."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"expected a 2-D class map, got shape {mask.shape}")
    if mask.max(initial=0) >= len(PALETTE):
        raise ValueError(f"class ids must be < {len(PALETTE)}, got max {mask.max()}")
    return PALETTE[mask.astype(np.int64)]


def focus_error_map(
    target: np.ndarray,
    prediction: np.ndarray,
    focus_classes: Sequence[int] = FOCUS_CLASSES,
) -> np.ndarray:
    """RGB map where TP/FP/FN refer to "any focus class" (oil or lookalike)."""
    truth = np.isin(target, list(focus_classes))
    predicted = np.isin(prediction, list(focus_classes))
    out = np.empty(target.shape + (3,), dtype=np.uint8)
    out[...] = ERROR_COLORS["tn"]
    out[truth & predicted] = ERROR_COLORS["tp"]
    out[~truth & predicted] = ERROR_COLORS["fp"]
    out[truth & ~predicted] = ERROR_COLORS["fn"]
    return out


def save_prediction_panel(
    save_path: str | Path,
    image: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    title: str = "",
    class_names: Sequence[str] = CLASS_NAMES,
    per_class_dice: Optional[dict] = None,
) -> Path:
    """Write a 4-panel PNG: input | ground truth | prediction | focus errors."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("input (VV)")
    axes[1].imshow(colorize(target))
    axes[1].set_title("ground truth")
    axes[2].imshow(colorize(prediction))
    axes[2].set_title("prediction")
    axes[3].imshow(focus_error_map(target, prediction))
    axes[3].set_title("focus errors (TP/FP/FN, oil+lookalike)")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PALETTE[index] / 255.0, label=name)
        for index, name in enumerate(class_names)
    ]
    axes[2].legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.6)

    caption = title
    if per_class_dice:
        caption += " | " + " ".join(f"{name}:{per_class_dice[name]:.3f}" for name in per_class_dice)
    figure.suptitle(caption, fontsize=11)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(figure)
    return save_path


__all__ = ["ERROR_COLORS", "PALETTE", "colorize", "focus_error_map", "save_prediction_panel"]
