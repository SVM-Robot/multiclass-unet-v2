"""Derive a validation fold for M4D and write it as a second manifest.

M4D ships train/test only, so a run has nothing to select on: the monitored
metric (``val_focus_dice``) does not exist, ``best.ckpt`` and early stopping
switch themselves off (src/train.py), and the checkpoint that gets evaluated is
whatever the final epoch happens to be. This script draws a val fold out of the
1002 train images and writes a *second* manifest; the shipped one is left
untouched, so the published no-val baseline (scripts/m4d_multi1.sh) stays
reproducible from the same data root.

The draw is stratified by class presence - an image's stratum is the set of
classes that occur in its mask - so the rare classes keep their share of the
val split, and it is deterministic given ``--seed``. Output goes next to the
shipped manifest as ``manifests/m4d_patch_manifest_val.tsv``, and the printed
sizes are what the ``m4d-val`` profile in src/config.py expects (902/100/110).

    srun -A NN8106K -p small -t 00:15:00 python scripts/make_m4d_val_fold.py

Only numpy and Pillow are needed, so this runs on a CPU node.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `python scripts/…` finds src/

from src.config import M4D_ROOT, CLASS_NAMES, get_profile


def class_presence(label_path: Path) -> tuple[int, ...]:
    """Sorted ids of the classes that occur in ``label_path`` (0 = sea is always there)."""
    with Image.open(label_path) as image:
        values = np.unique(np.asarray(image.convert("L")))
    return tuple(int(v) for v in values)


def allocate(sizes: list[int], fraction: float) -> list[int]:
    """Largest-remainder apportionment of ``round(fraction * sum(sizes))`` over ``sizes``."""
    total = round(fraction * sum(sizes))
    exact = [fraction * size for size in sizes]
    quota = [int(value) for value in exact]
    remainder = total - sum(quota)
    order = sorted(range(len(sizes)), key=lambda i: (exact[i] - quota[i], sizes[i]), reverse=True)
    for i in order[:remainder]:
        quota[i] += 1
    # A stratum never gives up more than it has (only reachable for tiny strata
    # with an aggressive fraction).
    return [min(q, size) for q, size in zip(quota, sizes)]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    profile = get_profile("m4d")
    parser.add_argument("--data-root", type=Path, default=M4D_ROOT, help="dataset root holding the manifests")
    parser.add_argument("--manifest", type=Path, default=None, help=f"source manifest (default: {{data-root}}/{profile.manifest_rel})")
    parser.add_argument("--out", type=Path, default=None, help="destination manifest (default: m4d_patch_manifest_val.tsv next to the source)")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="share of the train split moved to val")
    parser.add_argument("--seed", type=int, default=0, help="seeds the per-stratum draw")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    data_root = args.data_root
    source = args.manifest or data_root / get_profile("m4d").manifest_rel
    destination = args.out or source.with_name("m4d_patch_manifest_val.tsv")
    if destination == source:
        raise SystemExit("Refusing to overwrite the shipped manifest; pass a different --out.")

    with open(source, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = list(reader.fieldnames or ())
        rows = list(reader)
    if "split" not in fieldnames:
        raise SystemExit(f"{source} has no 'split' column.")

    counts = Counter(row["split"] for row in rows)
    if counts.get("val"):
        raise SystemExit(f"{source} already has {counts['val']} val rows; nothing to derive.")
    train = [(i, row) for i, row in enumerate(rows) if row["split"] == "train"]

    strata: dict[tuple[int, ...], list[int]] = {}
    for index, row in train:
        label_path = data_root / row["label_path"]
        if not label_path.is_file():
            raise SystemExit(f"Missing label file {label_path}; is --data-root right?")
        strata.setdefault(class_presence(label_path), []).append(index)

    keys = sorted(strata)
    quota = allocate([len(strata[key]) for key in keys], args.val_fraction)
    chosen: set[int] = set()
    for key, take in zip(keys, quota):
        members = sorted(strata[key], key=lambda i: rows[i]["image_path"])
        picked = random.Random(f"{args.seed}:{key}").sample(members, take)
        chosen.update(picked)

    for index in chosen:
        rows[index]["split"] = "val"

    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    sizes = Counter(row["split"] for row in rows)
    print(f"wrote {destination}")
    for split in ("train", "val", "test"):
        print(f"  {split:5s} {sizes.get(split, 0)}")
    print(f"seed={args.seed} val_fraction={args.val_fraction} strata={len(keys)}")
    for split in ("train", "val", "test"):
        subset = [row for row in rows if row["split"] == split]
        per_class = {
            name: sum(1 for row in subset if class_id in class_presence(data_root / row["label_path"]))
            for class_id, name in enumerate(CLASS_NAMES)
        }
        share = " ".join(f"{name}={count}/{len(subset)}" for name, count in per_class.items())
        print(f"  {split:5s} images containing: {share}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
