"""Analysis helpers shared by the notebooks and ``src.summarize_seeds``.

Everything the notebooks show is computed here, so they stay thin and these
functions remain testable without a kernel.

Importing this module needs **numpy only** (plus matplotlib for the figures):
torch, rasterio and segmentation-models-pytorch are imported inside
:func:`predict_sample`, which is the single function that needs them. That is
what lets ``notebooks/summarize_seeds.ipynb`` run on the light
``venv-notebook`` environment.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from src.config import CLASS_NAMES, FOCUS_CLASSES, METRIC_NOTE


def eval_dir(run_dir: str | Path, split: str) -> Path:
    return Path(run_dir) / f"eval_{split}"


def load_summary(run_dir: str | Path, split: str) -> dict:
    path = eval_dir(run_dir, split) / f"summary_{split}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist yet. Run: python -m src.evaluate --checkpoint <run>/best.ckpt --split {split}"
        )
    return json.loads(path.read_text())


def is_stale_summary(summary: dict) -> bool:
    """True for a summary written before the absent-class metric fix.

    Such files (no ``focus_dice_present`` key) still contain the inflated
    ``eps/eps`` per-class scores, so they must not be averaged together with new
    ones; regenerate with ``python -m src.evaluate --checkpoint <run>/best.ckpt``.
    """
    return "focus_dice_present" not in summary


STALE_NOTE = (
    "_entries marked \\* were written before the absent-class metric fix; they still use the old "
    "inflated per-image dice - re-run `python -m src.evaluate --checkpoint <run>/best.ckpt`_"
)


def _mean_std(values) -> tuple[float, float]:
    """Mean and std over the runs that carry the metric (``nan`` when none does).

    The Dice columns every summary has are averaged over all runs; the IoU columns
    arrived with the M4D support, so a run evaluated before that has no ``miou``
    key and must not turn the average of the runs that do into ``nan``.
    """
    finite = np.asarray(list(values), dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(finite.mean()), float(finite.std())


def _fmt(value: float | None, digits: int = 3) -> str:
    """Format a metric, or ``n/a`` when the run does not have it."""
    return f"{value:.{digits}f}" if value is not None and np.isfinite(value) else "n/a"


def _report(value: float | None) -> float | None:
    """The metric as it goes into the report dict: ``None`` when nothing was averaged.

    ``nan`` cannot represent that: it is not valid JSON and ``nan != nan``, so two
    reports of the same runs (explicit list vs. glob) would never compare equal.
    """
    return None if value is None or not np.isfinite(value) else float(value)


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


def predict_sample(
    module,
    data_root: str | Path,
    split: str,
    index: int,
    device: str = "cpu",
    dataset: str | None = None,
) -> dict:
    """Run a single dataset sample through a loaded module (needs torch).

    ``dataset`` selects the profile whose normalisation and padding are applied;
    ``None`` means the default (peru).
    """
    import torch
    from dataclasses import replace

    from src.config import get_profile
    from src.data import load_mask, read_band, to_tensor
    from src.datamodule import SegDataModule
    from src.metrics import batch_stats, scores_from_stats

    profile = replace(get_profile(dataset), data_root=Path(data_root))
    channels = int(module.hparams.in_channels)
    datamodule = SegDataModule(
        profile=profile, batch_size=1, num_workers=0, channels=channels, augment=False, pin_memory=False
    )
    sample = datamodule.samples(split)[index]
    raw = read_band(sample.image_path)
    target = load_mask(sample.label_path)
    tensor = to_tensor(raw, profile, channels)[None]
    with torch.no_grad():
        logits = module.to(device)(tensor.to(device)).float().cpu()
    # Drop the padding: it is not part of the image and must not be shown or scored.
    logits = logits[..., : raw.shape[0], : raw.shape[1]]
    prediction = logits[0].argmax(0).numpy().astype(np.int64)
    metrics = scores_from_stats(*batch_stats(logits, torch.from_numpy(target)[None]))
    return {
        "sample_id": sample.sample_id,
        "scene_id": sample.scene_id,
        "raw": raw,
        "target": target,
        "prediction": prediction,
        "metrics": metrics,
    }


def list_runs(runs_root: str | Path, split: str = "test", pattern: str = "*") -> list[Path]:
    """Run directories under ``runs_root`` that have an ``eval_<split>`` summary."""
    runs_root = Path(runs_root)
    return sorted(
        directory
        for directory in runs_root.glob(pattern)
        if (eval_dir(directory, split) / f"summary_{split}.json").is_file()
    )


def select_runs(
    runs_root: str | Path,
    names: Sequence[str] | None = None,
    split: str = "test",
    pattern: str = "*",
) -> list[Path]:
    """The named runs, or every run matching ``pattern`` when ``names`` is empty."""
    available = list_runs(runs_root, split=split, pattern=pattern)
    if not names:
        if not available:
            raise FileNotFoundError(
                f"no run under {runs_root} matching {pattern!r} has an eval_{split} summary; "
                "did you evaluate the checkpoints? python -m src.evaluate --checkpoint <run>/best.ckpt --split test"
            )
        return available
    by_name = {run.name: run for run in available}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise FileNotFoundError(
            f"no run named {missing} with an eval_{split} summary under {runs_root}; "
            f"available: {sorted(by_name)}"
        )
    return [by_name[name] for name in names]


def runs_overview_markdown(runs_root: str | Path, pattern: str = "*") -> str:
    """Which runs exist under ``runs_root`` and their focus dice on val / test."""
    runs_root = Path(runs_root)
    candidates = sorted(directory for directory in runs_root.glob(pattern) if directory.is_dir())
    if not candidates:
        return f"_no run directory matching `{pattern}` under `{runs_root}`_"
    lines = ["| run | val focus dice | test focus dice |", "| --- | --- | --- |"]
    stale = False
    for run in candidates:
        cells = []
        for split in ("val", "test"):
            path = eval_dir(run, split) / f"summary_{split}.json"
            if not path.is_file():
                cells.append("-")
                continue
            summary = json.loads(path.read_text())
            stale = stale or is_stale_summary(summary)
            cells.append(f"{summary['focus_dice']:.4f}{' *' if is_stale_summary(summary) else ''}")
        lines.append(f"| `{run.name}` | {cells[0]} | {cells[1]} |")
    if stale:
        lines += ["", STALE_NOTE]
    return "\n".join(lines)


def compare_runs(
    runs: Sequence[str | Path],
    split: str = "test",
    class_names: Sequence[str] = CLASS_NAMES,
) -> tuple[str, dict]:
    """Aggregate ``eval_<split>/summary_<split>.json`` over an explicit list of runs.

    Two tables come out of it: pooled/image-wise Dice (the repository's own
    headline, ``focus_dice``) and pooled IoU per class with ``mIoU`` (the M4D
    literature's convention). Runs whose summary has no IoU - everything
    evaluated before the M4D support - are reported as ``n/a`` and left out of
    the IoU means instead of poisoning them.
    """
    runs = [Path(run) for run in runs]
    if not runs:
        raise ValueError("compare_runs() needs at least one run directory")

    summaries = [load_summary(run, split) for run in runs]
    pooled = np.array([[summary["per_class"][name]["dice_dataset"] for name in class_names] for summary in summaries])
    present = np.array([[summary["per_class"][name]["dice"] for name in class_names] for summary in summaries])
    focus = np.array([summary["focus_dice"] for summary in summaries])
    # Summaries from before the metric fix cannot provide this column.
    focus_present = np.array([summary.get("focus_dice_present", np.nan) for summary in summaries])
    micro = np.array([summary["micro_dice"] for summary in summaries])
    # IoU is the M4D literature's headline convention; summaries written before that
    # key existed simply have no IoU to average, so it is read defensively.
    iou_pooled = np.array(
        [[summary["per_class"][name].get("iou_dataset", np.nan) for name in class_names] for summary in summaries],
        dtype=float,
    )
    iou_present = np.array(
        [[summary["per_class"][name].get("iou", np.nan) for name in class_names] for summary in summaries],
        dtype=float,
    )
    miou_stored = np.array([summary.get("miou", np.nan) for summary in summaries], dtype=float)
    # A summary predating the `miou` field still carries the per-class IoUs that mIoU is
    # the mean of, so derive it. Only when every class is scored: `miou` in
    # src.metrics averages the classes present in the data, not all five blindly.
    derived = np.where(np.isfinite(iou_pooled).all(axis=1), iou_pooled.mean(axis=1), np.nan)
    miou = np.where(np.isfinite(miou_stored), miou_stored, derived)
    micro_iou = np.array([summary.get("micro_iou", np.nan) for summary in summaries], dtype=float)

    lines = [
        f"**{len(runs)} runs** on split `{split}`: "
        + ", ".join(f"`{run.name}`" for run in runs),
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
    # The same runs in the convention the M4D literature quotes: per-class IoU pooled
    # over the split, averaged over the five classes (= mIoU).
    miou_mean, miou_std = _mean_std(miou)
    micro_iou_mean, micro_iou_std = _mean_std(micro_iou)
    iou_columns = [_mean_std(iou_pooled[:, i]) for i in range(len(class_names))]
    lines += [
        "",
        "| run | mIoU | micro IoU | " + " | ".join(f"IoU {name} (pooled)" for name in class_names) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in class_names) + " |",
    ]
    for position, (run, summary) in enumerate(zip(runs, summaries)):
        values = " | ".join(_fmt(summary["per_class"][name].get("iou_dataset", np.nan)) for name in class_names)
        # The effective mIoU: stored when the summary has it, derived from the IoUs otherwise.
        lines.append(
            f"| {run.name} | {_fmt(miou[position])} | {_fmt(summary.get('micro_iou', np.nan))}"
            f" | {values} |"
        )
    lines.append(
        f"| **mean +- std** | {_fmt(miou_mean, 4)} +- {_fmt(miou_std, 4)} | "
        f"{_fmt(micro_iou_mean, 4)} +- {_fmt(micro_iou_std, 4)} | "
        + " | ".join(f"{_fmt(m, 4)} +- {_fmt(s, 4)}" for m, s in iou_columns)
        + " |"
    )
    # Sorted: the report must not depend on the order the runs were listed in.
    derived_only = sorted(
        run.name for run, stored, value in zip(runs, miou_stored, miou) if not np.isfinite(stored) and np.isfinite(value)
    )
    missing_miou = sorted(run.name for run, value in zip(runs, miou) if not np.isfinite(value))
    if derived_only:
        lines += [
            "",
            "_summaries predating the `miou` field: "
            + ", ".join(f"`{name}`" for name in derived_only)
            + ", mIoU taken as the mean of their per-class IoUs_",
        ]
    if missing_miou:
        lines += [
            "",
            "_mIoU is n/a for "
            + ", ".join(f"`{name}`" for name in missing_miou)
            + f"_: those summaries carry no per-class IoU either - regenerate with "
            f"`python -m src.evaluate --checkpoint <run>/best.ckpt --split {split}`_",
        ]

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
        "miou_mean": _report(miou_mean),
        "miou_std": _report(miou_std),
        "micro_iou_mean": _report(micro_iou_mean),
        "micro_iou_std": _report(micro_iou_std),
        "per_class_iou_mean": {name: _report(iou_columns[i][0]) for i, name in enumerate(class_names)},
        "per_class_iou_std": {name: _report(iou_columns[i][1]) for i, name in enumerate(class_names)},
        "per_class_iou_present_mean": {
            name: _report(_mean_std(iou_present[:, i])[0]) for i, name in enumerate(class_names)
        },
        "per_class_iou_present_std": {
            name: _report(_mean_std(iou_present[:, i])[1]) for i, name in enumerate(class_names)
        },
        "focus_classes": [class_names[index] for index in FOCUS_CLASSES],
    }
    if derived_only:
        report["runs_with_derived_miou"] = derived_only
    if missing_miou:
        report["runs_without_miou"] = missing_miou
    if any(is_stale_summary(summary) for summary in summaries):
        lines += ["", STALE_NOTE]
        report["stale_runs"] = [run.name for run, summary in zip(runs, summaries) if is_stale_summary(summary)]
    return "\n".join(lines), report


def compare_seeds(
    runs_root: str | Path,
    split: str = "test",
    pattern: str = "*",
    class_names: Sequence[str] = CLASS_NAMES,
) -> tuple[str, dict]:
    """``compare_runs`` over every run under ``runs_root`` matching ``pattern``."""
    runs = select_runs(runs_root, split=split, pattern=pattern)
    return compare_runs(runs, split, class_names)


def comparison_figure(
    runs: Sequence[str | Path],
    split: str = "test",
    class_names: Sequence[str] = CLASS_NAMES,
):
    """Focus dice per run (left) and per-class pooled dice per run (right)."""
    import matplotlib.pyplot as plt

    runs = [Path(run) for run in runs]
    summaries = [load_summary(run, split) for run in runs]
    names = [run.name for run in runs]
    colors = plt.get_cmap("tab10").colors

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    positions = np.arange(len(runs))
    focus = [summary["focus_dice"] for summary in summaries]
    axes[0].bar(positions, focus, color=[colors[index % 10] for index in range(len(runs))])
    axes[0].axhline(float(np.mean(focus)), color="black", linestyle="--", linewidth=1, label=f"mean {np.mean(focus):.3f}")
    axes[0].set_xticks(positions, names, rotation=30, ha="right")
    axes[0].set_ylabel("dice")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"focus dice (pooled) on `{split}`")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    width = 0.8 / max(len(runs), 1)
    class_positions = np.arange(len(class_names))
    for index, (name, summary) in enumerate(zip(names, summaries)):
        axes[1].bar(
            class_positions + index * width - 0.4 + width / 2,
            [summary["per_class"][name_]["dice_dataset"] for name_ in class_names],
            width=width,
            label=name,
            color=colors[index % 10],
        )
    axes[1].set_xticks(class_positions, class_names)
    axes[1].set_ylabel("dice")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("per-class dice (pooled)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=7)
    figure.tight_layout()
    return figure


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
    "compare_runs",
    "compare_seeds",
    "comparison_figure",
    "confusion_figure",
    "eval_dir",
    "focus_distribution_figure",
    "is_stale_summary",
    "list_runs",
    "load_per_sample",
    "load_summary",
    "panel_paths",
    "per_class_figure",
    "per_sample_markdown",
    "predict_sample",
    "runs_overview_markdown",
    "sample_figure",
    "select_runs",
    "show_image",
    "summary_markdown",
]
