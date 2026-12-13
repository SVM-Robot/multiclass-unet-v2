"""Evaluate a trained checkpoint on the validation or test split.

    python -m src.evaluate --checkpoint runs/unetpp_r34/best.ckpt --split test

Writes into ``<checkpoint dir>/eval_<split>/``:

* ``summary_<split>.json``   per-class metrics, macro/micro summary, confusion matrix,
                             plus the split-level uncertainty budget
* ``per_sample_<split>.csv`` per-image dice per class and per-image uncertainty
                             (entropy, margin, ambiguous / confidently-wrong shares)
* ``panels/*.png``           input | ground truth | prediction | focus-error panels
* ``probs/*.npz``            with ``--save-probabilities``: the softmax, the truth
                             mask and the input band of every image, so the
                             uncertainty analysis and its notebook run anywhere
                             with numpy alone (``src.uncertainty``)
* ``eval_args.json``         exact command line and resolved settings

Runs on CPU, so it can also be used locally after cloning the repository and
downloading a checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.config import CLASS_NAMES, DEFAULT_PROFILE, FOCUS_CLASSES, PROFILES, get_profile
from src.data import read_band, to_tensor
from src.datamodule import SegDataModule
from src.lit_module import load_trained_module
from src.metrics import MetricAccumulator, batch_stats, per_image_scores, pixel_confusion, valid_crop
from src import uncertainty
from src.visualize import save_prediction_panel


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=sorted(PROFILES), default=DEFAULT_PROFILE)
    parser.add_argument("--data-root", type=Path, default=None, help="default: the root of --dataset")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: <checkpoint dir>/eval_<split>")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--max-samples", type=int, default=-1, help="-1 = the whole split")
    parser.add_argument("--save-panels", type=int, default=8, help="number of prediction panels to write (0 disables)")
    parser.add_argument("--panel-seed", type=int, default=0)
    parser.add_argument(
        "--save-probabilities",
        action="store_true",
        default=False,
        help="write eval_<split>/probs/<sample_id>.npz (softmax, mask, input) for src.uncertainty",
    )
    parser.add_argument(
        "--prob-dtype",
        choices=uncertainty.PROB_DTYPES,
        default="float16",
        help="float16 keeps the probabilities exact; uint8 stores round(p*255) in a quarter of the space",
    )
    parser.add_argument(
        "--prob-layout",
        choices=uncertainty.PAYLOAD_LAYOUTS,
        default="probs+target+image",
        help="which arrays a payload carries; probs+target+image makes the notebook self-contained",
    )
    parser.add_argument("--entropy-threshold", type=float, default=uncertainty.DEFAULT_ENTROPY_THRESHOLD)
    parser.add_argument("--margin-threshold", type=float, default=uncertainty.DEFAULT_MARGIN_THRESHOLD)
    parser.add_argument("--allow-split-mismatch", action="store_true", default=False)
    return parser.parse_args(argv)


def resolve_device(device: str) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is not available")
    return device


@torch.no_grad()
def predict(module, images: torch.Tensor, device: str) -> torch.Tensor:
    return module(images.to(device)).float().cpu()


def main(argv=None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)

    module, checkpoint = load_trained_module(args.checkpoint, map_location="cpu")
    module = module.to(device)
    hparams = module.hparams
    channels = int(hparams.in_channels)
    num_classes = int(hparams.num_classes)
    class_names = list(CLASS_NAMES[:num_classes])
    print(
        f"checkpoint={args.checkpoint} arch={hparams.arch} encoder={hparams.encoder_name} "
        f"weights={hparams.encoder_weights} channels={channels} classes={num_classes}",
        flush=True,
    )
    if checkpoint.get("epoch") is not None:
        print(f"checkpoint_epoch={checkpoint['epoch']} step={checkpoint.get('global_step')}", flush=True)

    profile = get_profile(args.dataset)
    if args.data_root is not None:
        profile = replace(profile, data_root=Path(args.data_root))
    print(f"dataset={profile.name} data_root={profile.data_root} pad_to={profile.pad_to}", flush=True)

    datamodule = SegDataModule(
        profile=profile,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        channels=channels,
        augment=False,
        pin_memory=device != "cpu",
        seed=0,
        allow_split_mismatch=args.allow_split_mismatch,
    )
    if not datamodule.has_split(args.split):
        raise SystemExit(f"dataset {profile.name!r} has no {args.split!r} split ({profile.manifest_rel})")
    samples = datamodule.samples(args.split)
    limit = len(samples) if args.max_samples < 0 else min(args.max_samples, len(samples))

    output_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).parent / f"eval_{args.split}"
    probs_dir = output_dir / "probs"
    loader = datamodule.loader(args.split, shuffle=False)
    accumulator = MetricAccumulator(num_classes, class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    rows: list[dict] = []
    seen = 0
    budget: dict[str, float] = {}
    uncertainty_classes = [index for index in FOCUS_CLASSES if index < num_classes]

    for batch in loader:
        if seen >= limit:
            break
        images, targets = batch["image"], batch["mask"]
        indices = [int(i) for i in batch["index"]]
        logits = predict(module, images, device)
        # Never score the padding that makes the batch rectangular.
        logits, targets = valid_crop(logits, targets, batch.get("valid_hw"))
        accumulator.update(logits, targets)
        confusion += pixel_confusion(logits, targets, num_classes)

        tp, fp, fn, _ = batch_stats(logits, targets, num_classes)
        dice = per_image_scores(tp, fp, fn)
        # One softmax per batch: the uncertainty columns, the payloads and the
        # per-image counts all read it, so nothing is recomputed per sample.
        probabilities = torch.softmax(logits, dim=1).numpy()
        focus_index = [index for index in FOCUS_CLASSES if index < num_classes]
        for position, sample_index in enumerate(indices):
            if seen >= limit:
                break
            seen += 1
            sample = samples[sample_index]
            # Only the focus classes that are actually present in this image take
            # part in the per-image focus score (see src.metrics for why).
            present_focus = [
                index for index in focus_index if int(tp[position, index] + fn[position, index]) > 0
            ]
            row = {
                "index": sample_index,
                "sample_id": sample.sample_id,
                "mask_id": sample.mask_id,
                "scene_id": sample.scene_id,
                "focus_dice": float(dice[position, present_focus].mean()) if present_focus else 0.0,
                "gt_focus_px": int(torch.isin(targets[position], torch.tensor(focus_index)).sum()),
                "pred_focus_px": int(torch.isin(logits[position].argmax(0), torch.tensor(focus_index)).sum()),
            }
            for class_index, name in enumerate(class_names):
                row[f"dice_{name}"] = float(dice[position, class_index])
                row[f"gt_px_{name}"] = int(tp[position, class_index] + fn[position, class_index])
            sample_probabilities = probabilities[position]
            sample_target = targets[position].numpy().astype(np.uint8)
            pixel_values = uncertainty.pixel_summary(
                sample_probabilities,
                sample_target,
                entropy_threshold=args.entropy_threshold,
                margin_threshold=args.margin_threshold,
            )
            row.update({key: value for key, value in pixel_values.items() if key != "pixels"})
            row["pixels"] = int(pixel_values["pixels"])
            for class_index in uncertainty_classes:
                row.update(
                    uncertainty.class_pixel_summary(
                        sample_probabilities,
                        sample_target,
                        class_index,
                        class_names[class_index],
                        entropy_threshold=args.entropy_threshold,
                        margin_threshold=args.margin_threshold,
                    )
                )
            for key, value in pixel_values.items():
                budget[key] = budget.get(key, 0.0) + float(value)
            rows.append(row)
            if args.save_probabilities:
                # The input band is not carried by the datamodule (it holds the
                # normalised tensor), so it is read back from disk - one small
                # JPEG/GeoTIFF per image, and only when the layout asks for it.
                raw = read_band(sample.image_path) if "image" in args.prob_layout else None
                uncertainty.save_payload(
                    uncertainty.payload_path(probs_dir, sample.sample_id),
                    probs=sample_probabilities,
                    target=sample_target if "target" in args.prob_layout else None,
                    image=raw,
                    prob_dtype=args.prob_dtype,
                )

    summary = accumulator.compute()
    summary["split"] = args.split
    summary["checkpoint"] = str(args.checkpoint)
    summary["class_names"] = class_names
    summary["confusion"] = confusion.tolist()
    summary["pred_pixel_share"] = (confusion.sum(0) / max(confusion.sum(), 1)).tolist()
    summary["truth_pixel_share"] = (confusion.sum(1) / max(confusion.sum(), 1)).tolist()

    output_dir.mkdir(parents=True, exist_ok=True)
    summary["uncertainty"] = {
        **budget,
        "entropy_threshold": args.entropy_threshold,
        "margin_threshold": args.margin_threshold,
        "categories": list(uncertainty.CATEGORY_NAMES),
    }
    (output_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))
    np.save(output_dir / f"confusion_{args.split}.npy", confusion)

    # The rows carry the uncertainty columns too, and every row has the same keys
    # (an absent class reports nan), so the header is simply the first row's order.
    fieldnames = list(rows[0]) if rows else (
        ["index", "sample_id", "mask_id", "scene_id", "focus_dice", "gt_focus_px", "pred_focus_px"]
        + [f"dice_{name}" for name in class_names]
        + [f"gt_px_{name}" for name in class_names]
    )
    with open(output_dir / f"per_sample_{args.split}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    (output_dir / "eval_args.json").write_text(
        json.dumps({**vars(args), "resolved": {"arch": hparams.arch, "encoder": hparams.encoder_name,
                                               "channels": channels, "num_classes": num_classes}}, indent=2, default=str)
    )

    print(f"evaluated {seen} images of split {args.split}", flush=True)
    from src.metrics import format_metrics

    print(format_metrics(summary, class_names), flush=True)

    if args.save_probabilities:
        uncertainty.write_meta(
            probs_dir,
            {
                "checkpoint": str(args.checkpoint),
                "dataset": profile.name,
                "split": args.split,
                "class_names": class_names,
                "num_classes": num_classes,
                "channel_class_ids": list(range(num_classes)),
                "prob_dtype": args.prob_dtype,
                "prob_layout": args.prob_layout,
                "entropy_threshold": args.entropy_threshold,
                "margin_threshold": args.margin_threshold,
                "samples": seen,
                "note": (
                    "probs/<sample_id>.npz: probs (C,H,W) over the classes above, target (H,W) class ids, "
                    "image (H,W) uint8. Cropped to the real image size; read with src.uncertainty.load_payload."
                ),
            },
        )
        print(f"probabilities={seen} dtype={args.prob_dtype} -> {probs_dir}", flush=True)

    if args.save_panels > 0 and rows:
        write_panels(module, samples, rows, args, device, output_dir, num_classes, class_names, channels, profile)

    print(f"output_dir={output_dir}", flush=True)
    return 0


@torch.no_grad()
def write_panels(module, samples, rows, args, device, output_dir, num_classes, class_names, channels, profile) -> None:
    """Panel for the worst focus-dice images plus a random subset of the rest."""
    # Images without an oil/look-alike pixel have no focus score to speak of.
    rankable = [row for row in rows if row["gt_focus_px"] > 0] or rows
    ranked = sorted(rankable, key=lambda row: row["focus_dice"])
    worst = ranked[: max(1, args.save_panels // 2)]
    chosen = {row["index"] for row in worst}
    remaining = [row for row in ranked if row["index"] not in chosen]
    rng = np.random.default_rng(args.panel_seed)
    extra = min(len(remaining), args.save_panels - len(worst))
    if extra > 0:
        picks = rng.choice(len(remaining), size=extra, replace=False)
        chosen.update(remaining[int(i)]["index"] for i in picks)

    from src.data import load_mask

    panel_dir = output_dir / "panels"
    by_index = {row["index"]: row for row in rows}
    for index in sorted(chosen):
        sample = samples[index]
        raw = read_band(sample.image_path)
        target = load_mask(sample.label_path)
        # Same padding as the datamodule: a depth-5 UNet++ needs multiples of 32.
        tensor = to_tensor(raw, profile, channels)[None]
        prediction = predict(module, tensor, device)[0].argmax(0).numpy().astype(np.int64)
        prediction = prediction[: raw.shape[0], : raw.shape[1]]
        row = by_index[index]
        dice_text = {name: row[f"dice_{name}"] for name in class_names}
        save_prediction_panel(
            panel_dir / f"{sample.sample_id}.png",
            image=raw,
            target=target,
            prediction=prediction,
            title=f"{sample.sample_id} scene={sample.scene_id} focus_dice={row['focus_dice']:.3f}",
            class_names=class_names,
            per_class_dice=dice_text,
        )
    print(f"panels={len(chosen)} -> {panel_dir}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
