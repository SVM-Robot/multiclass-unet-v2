"""Analysis helpers shared by ``notebooks/inspect_results.ipynb`` and ``src.summarize_seeds``.

Everything the notebook shows is computed here, so the notebook stays thin and
these functions remain testable without a kernel.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from src.config import CLASS_NAMES, FOCUS_CLASSES
from src.data import load_mask, normalize_image, read_band
from src.metrics import METRIC_NOTE


def eval_dir(run_dir: str | Path, split: str) -> Path:
    return Path(run_dir) / f"eval_{split}"


def load_summary(run_dir: str | Path, split: str) -> dict:
    path = eval_dir(run_dir, split) / f"summary_{split}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist yet. Run: python -m src.evaluate --checkpoint <run>/best.ckpt --split {split}"
        )
    return json.loads(path.read_text())


def summary_markdown(summary: dict, class_names: Sequence[str] = CLASS_NAMES) -> str:
    """Markdown table of per-class metrics plus the headline numbers."""
    lines = [
        f"**split `{summary.get('split')}`** - {summary['num_images']} images - "
        f"**focus dice {summary['focus_dice']:.4f}** (pooled, oil + look-alike) - "
        f"present-only {summary['focus_dice_present']:.4f} - "
        f"macro dice {summary['macro_dice']:.4f} - "
        f"micro dice {summary['micro_dice']:.4f}, micro IoU {summary['micro_iou']:.4f}",
        "",
        f"_{METRIC_NOTE}_",
        "",
        "| class | dice (present) | dice (pooled) | IoU (pooled) | precision (pooled) | recall (pooled) "
        "| images with class | pixels |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in class_names:
        entry = summary["per_class"][name]
        lines.append(
            f"| {name} | {entry['dice']:.4f} | {entry['dice_dataset']:.4f} | "
            f"{entry['iou_dataset']:.4f} | {entry['precision_dataset']:.4f} | "
            f"{entry['recall_dataset']:.4f} | "
            f"{entry['images_present']}/{summary['num_images']} | {entry['pixels']} |"
        )
    return "\n".join(lines)


def load_per_sample(run_dir: str | Path, split: str) -> list[dict]:
    path = eval_dir(run_dir, split) / f"per_sample_{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist yet; run src.evaluate first")
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            parsed: dict = {}
            for key, value in row.items():
                if key in ("sample_id", "mask_id", "scene_id"):
                    parsed[key] = value
                elif key in ("index", "gt_focus_px", "pred_focus_px"):
                    parsed[key] = int(value)
                else:
                    parsed[key] = float(value)
            rows.append(parsed)
    return rows


def per_sample_markdown(
    rows: Iterable[dict],
    class_names: Sequence[str] = CLASS_NAMES,
    top_n: int = 10,
    worst: bool = True,
) -> str:
    # Images without an oil/look-alike pixel have no focus score; see src.metrics.
    rows = [row for row in rows if row.get("gt_focus_px", 1) > 0]
    ordered = sorted(rows, key=lambda row: row["focus_dice"], reverse=not worst)[:top_n]
    header = "| # | sample | scene | focus dice | " + " | ".join(f"dice {name}" for name in class_names) + " | gt px | pred px |"
    separator = "| --- | --- | --- | --- | " + " | ".join("---" for _ in class_names) + " | --- | --- |"
    lines = [header, separator]
    for row in ordered:
        dices = " | ".join(f"{row[f'dice_{name}']:.3f}" for name in class_names)
        lines.append(
            f"| {row['index']} | {row['sample_id']} | {row['scene_id']} | {row['focus_dice']:.3f} | "
            f"{dices} | {row['gt_focus_px']} | {row['pred_focus_px']} |"
        )
    return "\n".join(lines)


def confusion_figure(summary: dict, class_names: Sequence[str] = CLASS_NAMES):
    """Rows = ground truth, columns = prediction."""
    import matplotlib.pyplot as plt

    confusion = np.asarray(summary["confusion"], dtype=np.float64)
    normalized = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1.0)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, matrix, title, fmt in (
        (axes[0], confusion, "pixels", "{:.0f}"),
        (axes[1], normalized, "row-normalised (recall)", "{:.2f}"),
    ):
        image = axis.imshow(matrix, cmap="magma", vmin=0)
        axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
        axis.set_yticks(range(len(class_names)), class_names)
        axis.set_xlabel("prediction")
        axis.set_ylabel("ground truth")
        axis.set_title(title)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    fmt.format(value),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value < matrix.max() * 0.6 else "black",
                )
        figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    return figure


def per_class_figure(summary: dict, class_names: Sequence[str] = CLASS_NAMES):
    import matplotlib.pyplot as plt

    dice_present = [summary["per_class"][name]["dice"] for name in class_names]
    dice_pooled = [summary["per_class"][name]["dice_dataset"] for name in class_names]
    positions = np.arange(len(class_names))
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(positions - 0.2, dice_present, width=0.4, label="dice (images with the class)")
    axis.bar(positions + 0.2, dice_pooled, width=0.4, label="dice (pooled pixels)")
    axis.axhline(summary["focus_dice"], color="red", linestyle="--", linewidth=1, label="focus dice (pooled)")
    axis.set_xticks(positions, class_names)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("score")
    axis.set_title("per-class dice")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    return figure


def focus_distribution_figure(rows: Iterable[dict]):
    import matplotlib.pyplot as plt

    values = [row["focus_dice"] for row in rows if row.get("gt_focus_px", 1) > 0]
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.hist(values, bins=20, range=(0, 1))
    axis.set_xlabel("per-image focus dice (oil + look-alike present in the image)")
    axis.set_ylabel("images")
    axis.set_title(f"{len(values)} images containing oil or look-alike (mean {np.mean(values):.3f})")
    figure.tight_layout()
    return figure


def panel_paths(run_dir: str | Path, split: str) -> list[Path]:
    directory = eval_dir(run_dir, split) / "panels"
    return sorted(directory.glob("*.png")) if directory.is_dir() else []


def show_image(path: str | Path):
    import matplotlib.pyplot as plt

    return plt.imread(path)


@torch.no_grad()
def predict_sample(module, data_root: str | Path, split: str, index: int, device: str = "cpu") -> dict:
    """Run a single dataset sample through a loaded module."""
    from src.datamodule import PeruDataModule

    channels = int(module.hparams.in_channels)
    datamodule = PeruDataModule(
        data_root=data_root, batch_size=1, num_workers=0, channels=channels, augment=False, pin_memory=False
    )
    sample = datamodule.samples(split)[index]
    raw = read_band(sample.image_path)
    target = load_mask(sample.label_path)
    tensor = torch.from_numpy(np.repeat(normalize_image(raw)[None], channels, axis=0))[None]
    logits = module.to(device)(tensor.to(device)).float().cpu()
    prediction = logits[0].argmax(0).numpy().astype(np.int64)

    from src.metrics import batch_stats, scores_from_stats

    metrics = scores_from_stats(*batch_stats(logits, torch.from_numpy(target)[None]))
    return {
        "sample_id": sample.sample_id,
        "scene_id": sample.scene_id,
        "raw": raw,
        "target": target,
        "prediction": prediction,
        "metrics": metrics,
    }


def compare_seeds(
    runs_root: str | Path,
    split: str = "test",
    pattern: str = "*",
    class_names: Sequence[str] = CLASS_NAMES,
) -> tuple[str, dict]:
    """Aggregate ``eval_<split>/summary_<split>.json`` over run directories."""
    runs_root = Path(runs_root)
    runs = sorted(
        directory for directory in runs_root.glob(pattern) if (eval_dir(directory, split) / f"summary_{split}.json").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"no run under {runs_root} matching {pattern!r} has an eval_{split} summary")

    summaries = [load_summary(run, split) for run in runs]
    pooled = np.array([[summary["per_class"][name]["dice_dataset"] for name in class_names] for summary in summaries])
    present = np.array([[summary["per_class"][name]["dice"] for name in class_names] for summary in summaries])
    focus = np.array([summary["focus_dice"] for summary in summaries])
    focus_present = np.array([summary["focus_dice_present"] for summary in summaries])
    micro = np.array([summary["micro_dice"] for summary in summaries])

    lines = [
        f"**{len(runs)} runs** (`{pattern}`) on split `{split}`",
        "",
        "| run | focus dice (pooled) | focus dice (present) | micro dice | "
        + " | ".join(f"dice {name} (pooled)" for name in class_names)
        + " |",
        "| --- | --- | --- | --- | " + " | ".join("---" for _ in class_names) + " |",
    ]
    for run, summary in zip(runs, summaries):
        values = " | ".join(f"{summary['per_class'][name]['dice_dataset']:.3f}" for name in class_names)
        lines.append(
            f"| {run.name} | {summary['focus_dice']:.3f} | {summary['focus_dice_present']:.3f} | "
            f"{summary['micro_dice']:.3f} | {values} |"
        )
    lines.append(
        f"| **mean +- std** | {focus.mean():.4f} +- {focus.std():.4f} | "
        f"{focus_present.mean():.4f} +- {focus_present.std():.4f} | "
        f"{micro.mean():.4f} +- {micro.std():.4f} | "
        + " | ".join(f"{pooled[:, i].mean():.4f} +- {pooled[:, i].std():.4f}" for i in range(len(class_names)))
        + " |"
    )
    report = {
        "runs": [run.name for run in runs],
        "focus_dice_mean": float(focus.mean()),
        "focus_dice_std": float(focus.std()),
        "focus_dice_present_mean": float(focus_present.mean()),
        "focus_dice_present_std": float(focus_present.std()),
        "micro_dice_mean": float(micro.mean()),
        "micro_dice_std": float(micro.std()),
        "per_class_mean": {name: float(pooled[:, i].mean()) for i, name in enumerate(class_names)},
        "per_class_std": {name: float(pooled[:, i].std()) for i, name in enumerate(class_names)},
        "per_class_present_mean": {name: float(present[:, i].mean()) for i, name in enumerate(class_names)},
        "per_class_present_std": {name: float(present[:, i].std()) for i, name in enumerate(class_names)},
        "focus_classes": [class_names[index] for index in FOCUS_CLASSES],
    }
    return "\n".join(lines), report


def sample_figure(result: dict, class_names: Sequence[str] = CLASS_NAMES):
    """Inline 4-panel figure for one :func:`predict_sample` result."""
    import matplotlib.pyplot as plt

    from src.visualize import PALETTE, colorize, focus_error_map

    figure, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(result["raw"], cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("input (VV)")
    axes[1].imshow(colorize(result["target"]))
    axes[1].set_title("ground truth")
    axes[2].imshow(colorize(result["prediction"]))
    axes[2].set_title("prediction")
    axes[3].imshow(focus_error_map(result["target"], result["prediction"]))
    axes[3].set_title("focus errors (TP/FP/FN)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PALETTE[index] / 255.0, label=name)
        for index, name in enumerate(class_names)
    ]
    axes[2].legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.6)
    figure.suptitle(
        f"{result['sample_id']} (scene {result['scene_id']}) - focus dice {result['metrics']['focus_dice']:.3f}"
    )
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    return figure


__all__ = [
    "compare_seeds",
    "confusion_figure",
    "eval_dir",
    "focus_distribution_figure",
    "load_per_sample",
    "load_summary",
    "panel_paths",
    "per_class_figure",
    "per_sample_markdown",
    "predict_sample",
    "sample_figure",
    "show_image",
    "summary_markdown",
]
