"""Colorisation and figures shared by ``evaluate.py`` and the results notebook."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.config import CLASS_NAMES, FOCUS_CLASSES
from src.uncertainty import CATEGORY_NAMES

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


#: Colours of the per-pixel verdicts in :func:`category_map_rgb`, in the order of
#: ``uncertainty.CATEGORY_NAMES``: right and sure, right but unsure, unsure and
#: wrong, wrong and sure. The last one is the one a model cannot be talked out of.
CATEGORY_COLORS = np.array(
    [
        [0, 0, 0],        # correct_confident: not interesting, stays black
        [255, 214, 0],    # correct_ambiguous
        [255, 122, 0],    # wrong_ambiguous
        [220, 0, 0],      # wrong_confident
    ],
    dtype=np.uint8,
)


def category_map_rgb(categories: np.ndarray) -> np.ndarray:
    """RGB map of a pixel-category map (see ``uncertainty.CATEGORY_NAMES``)."""
    categories = np.asarray(categories)
    if categories.ndim != 2:
        raise ValueError(f"expected a 2-D category map, got shape {categories.shape}")
    if categories.max(initial=0) >= len(CATEGORY_COLORS):
        raise ValueError(f"category codes must be < {len(CATEGORY_COLORS)}, got max {categories.max()}")
    return CATEGORY_COLORS[categories.astype(np.int64)]


def crop_window(*arrays: np.ndarray, crop: Sequence[int] | None):
    """Apply a ``(y0, y1, x0, x1)`` window to every array (``None`` = unchanged)."""
    if crop is None:
        return arrays
    y0, y1, x0, x1 = (int(value) for value in crop)
    return tuple(np.asarray(array)[y0:y1, x0:x1] for array in arrays)


def uncertainty_figure(
    *,
    image: Optional[np.ndarray],
    target: np.ndarray,
    prediction: np.ndarray,
    categories: np.ndarray,
    normalized_entropy: np.ndarray,
    margin: np.ndarray,
    title: str = "",
    class_names: Sequence[str] = CLASS_NAMES,
    crop: Sequence[int] | None = None,
):
    """The seven-panel uncertainty figure: input | truth | prediction | verdict |
    entropy | margin | focus errors.

    ``crop`` magnifies a window (``y0, y1, x0, x1``) of every panel, which is how one
    oil/look-alike patch is examined at pixel level. Returns the figure, so the
    notebook can show it inline and ``save_uncertainty_panel`` can write it.
    """
    import matplotlib.pyplot as plt

    image, target, prediction, categories, normalized_entropy, margin = crop_window(
        image if image is not None else np.zeros_like(target),
        target,
        prediction,
        categories,
        normalized_entropy,
        margin,
        crop=crop,
    )

    figure, axes = plt.subplots(1, 7, figsize=(30, 5))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("input")
    axes[1].imshow(colorize(target))
    axes[1].set_title("ground truth")
    axes[2].imshow(colorize(prediction))
    axes[2].set_title("prediction")
    axes[3].imshow(category_map_rgb(categories))
    axes[3].set_title("verdict (ambig / wrong&sure)")
    entropy_artist = axes[4].imshow(normalized_entropy, cmap="inferno", vmin=0, vmax=1)
    axes[4].set_title("normalized entropy")
    margin_artist = axes[5].imshow(margin, cmap="viridis", vmin=0, vmax=1)
    axes[5].set_title("margin (p1st - p2nd)")
    axes[6].imshow(focus_error_map(target, prediction))
    axes[6].set_title("focus errors (TP/FP/FN)")
    figure.colorbar(entropy_artist, ax=axes[4], fraction=0.046)
    figure.colorbar(margin_artist, ax=axes[5], fraction=0.046)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PALETTE[index] / 255.0, label=name)
        for index, name in enumerate(class_names)
    ] + [
        plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[index] / 255.0, label=CATEGORY_NAMES[index])
        for index in (1, 2, 3)
    ]
    axes[3].legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.6)
    figure.suptitle(title, fontsize=12)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    return figure


def save_uncertainty_panel(
    save_path: str | Path,
    *,
    image: Optional[np.ndarray],
    target: np.ndarray,
    prediction: np.ndarray,
    categories: np.ndarray,
    normalized_entropy: np.ndarray,
    margin: np.ndarray,
    title: str = "",
    class_names: Sequence[str] = CLASS_NAMES,
    crop: Sequence[int] | None = None,
) -> Path:
    """Write the seven-panel uncertainty figure (:func:`uncertainty_figure`) to a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure = uncertainty_figure(
        image=image,
        target=target,
        prediction=prediction,
        categories=categories,
        normalized_entropy=normalized_entropy,
        margin=margin,
        title=title,
        class_names=class_names,
        crop=crop,
    )
    figure.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(figure)
    return save_path


def probability_figure(
    *,
    image: Optional[np.ndarray],
    target: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "",
    crop: Sequence[int] | None = None,
    prediction: Optional[np.ndarray] = None,
):
    """Figure with the input, the truth, the prediction and every probability channel.

    Used by the notebook (and ``src.inspect --probabilities``) for the "show me one
    full sample" view: the probability panels are what the argmax throws away.
    """
    import matplotlib.pyplot as plt

    image, target, probs = crop_window(
        image if image is not None else np.zeros_like(target), target, probs, crop=crop
    )
    if prediction is not None:
        prediction = crop_window(prediction, crop=crop)[0]
    channels = probs.shape[0]
    columns = channels + 3
    figure, axes = plt.subplots(1, columns, figsize=(4.2 * columns, 4.6))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("input")
    axes[1].imshow(colorize(target))
    axes[1].set_title("ground truth")
    if prediction is None:
        prediction = probs.argmax(0)
    axes[2].imshow(colorize(prediction))
    axes[2].set_title("prediction (argmax)")
    for channel in range(channels):
        artist = axes[3 + channel].imshow(probs[channel], cmap="magma", vmin=0, vmax=1)
        axes[3 + channel].set_title(f"p({class_names[channel]})")
        figure.colorbar(artist, ax=axes[3 + channel], fraction=0.046)
    figure.suptitle(title, fontsize=12)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    return figure


def object_area_figure(summary: dict, *, title: str = "object error by area"):
    """Wrong fraction against object area, one line per class (from ``uncertainty.object_summary``)."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.6))
    for class_name, bands in summary.get("area_bins", {}).items():
        x = [max(np.sqrt(max(band["lower"], 1) * (band["upper"] or (band["lower"] * 2 + 1))), 1) for band in bands]
        y = [band["wrong_frac_weighted"] for band in bands]
        axis.plot(x, y, marker="o", label=class_name)
        for xv, yv, band in zip(x, y, bands):
            axis.annotate(str(band["objects"]), (xv, yv), textcoords="offset points", xytext=(0, 6), fontsize=7)
    axis.set_xscale("log")
    axis.set_xlabel("object area (px, sqrt of the bin)")
    axis.set_ylabel("fraction of the object's pixels misclassified")
    axis.set_title(title + " (labels = objects in the bin)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    return figure


def object_boundary_figure(summary: dict, *, title: str = "boundary against interior"):
    """Boundary and interior wrong rate of the truth objects, per class."""
    import matplotlib.pyplot as plt

    classes = [
        (name, entry["truth"])
        for name, entry in summary.get("classes", {}).items()
        if "truth" in entry
    ]
    figure, axis = plt.subplots(figsize=(1.6 * len(classes) + 3, 4.4))
    positions = np.arange(len(classes))
    boundary = [entry["boundary_wrong_rate"] for _, entry in classes]
    interior = [entry["interior_wrong_rate"] for _, entry in classes]
    axis.bar(positions - 0.2, boundary, width=0.4, label="boundary (1 px ring)")
    axis.bar(positions + 0.2, interior, width=0.4, label="interior")
    axis.set_xticks(positions, [name for name, _ in classes])
    axis.set_ylabel("fraction misclassified")
    axis.set_title(title)
    axis.legend(fontsize=8)
    figure.tight_layout()
    return figure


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


__all__ = [
    "CATEGORY_COLORS",
    "ERROR_COLORS",
    "PALETTE",
    "category_map_rgb",
    "colorize",
    "crop_window",
    "focus_error_map",
    "object_area_figure",
    "object_boundary_figure",
    "probability_figure",
    "save_prediction_panel",
    "save_uncertainty_panel",
    "uncertainty_figure",
]
