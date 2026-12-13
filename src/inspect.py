"""Inspect where a trained run is confused - by sample and by object.

    python -m src.inspect --run runs/m4dval_unetpp_r34_seed42 --split test --table
    python -m src.inspect --run runs/m4dval_unetpp_r34_seed42 --split test --samples worst:8
    python -m src.inspect --run runs/m4dval_unetpp_r34_seed42 --split test --samples 3,17 --zoom 200,500,300,700
    python -m src.inspect --run runs/m4dval_unetpp_r34_seed42 --split test --objects

Reads ``eval_<split>/probs/`` as written by ``src.evaluate --save-probabilities``.
Everything except ``--zoom`` drawing and ``--objects`` works from those payloads
alone, so no checkpoint, dataset or GPU is needed. Pass ``--checkpoint`` to fall
back to live inference for the handful of samples being drawn.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import CLASS_NAMES, DEFAULT_PROFILE, PROFILES, get_profile
from src import uncertainty
from src.visualize import (
    object_area_figure,
    object_boundary_figure,
    probability_figure,
    save_uncertainty_panel,
)

#: Columns that make a sample "interesting", mapped to the sort direction.
RANKS = {
    "focus_dice": False,  # the per-image focus dice, low first
    "frac_confident_wrong": True,
    "frac_ambiguous": True,
    "entropy_mean": True,
    "confident_wrong_px": True,
    "oil_confident_wrong_px": True,
    "oil_wrong_px": True,
    "lookalike_confident_wrong_px": True,
    "lookalike_wrong_px": True,
    "lookalike_frac_wrong": True,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run directory, e.g. runs/m4dval_unetpp_r34_seed42")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--probs-dir", type=Path, default=None, help="default: <run>/eval_<split>/probs")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: <run>/eval_<split>/inspect")
    parser.add_argument(
        "--samples",
        type=str,
        default=None,
        help="worst:N, random:N, or sample ids / indices; default: worst:8 unless --table/--objects is given",
    )
    parser.add_argument("--rank", choices=sorted(RANKS), default="confident_wrong_px")
    parser.add_argument("--table", action="store_true", default=False, help="print the ranked per-image table")
    parser.add_argument("--objects", action="store_true", default=False, help="object table, summary and figures")
    parser.add_argument("--probabilities", action="store_true", default=False, help="also draw the probability grid")
    parser.add_argument("--zoom", type=str, default=None, help="y0,y1,x0,x1 window for the figures")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--min-area", type=int, default=uncertainty.DEFAULT_MIN_AREA)
    parser.add_argument("--limit", type=int, default=-1, help="max samples in --objects (-1 = all)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="fall back to live inference for --samples")
    parser.add_argument("--dataset", choices=sorted(PROFILES), default=DEFAULT_PROFILE)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--seed", type=int, default=0, help="sampling seed for random:N")
    return parser.parse_args(argv)


def resolve_dirs(args) -> tuple[Path, Path]:
    eval_dir = args.run / f"eval_{args.split}"
    probs_dir = args.probs_dir or eval_dir / "probs"
    output_dir = args.output_dir or eval_dir / "inspect"
    return probs_dir, output_dir


def parse_samples(spec: str) -> tuple[str, str | int]:
    if ":" in spec:
        mode, _, count = spec.partition(":")
        if mode not in ("worst", "random"):
            raise SystemExit(f"--samples mode must be 'worst' or 'random', got {mode!r}")
        return mode, int(count)
    return "explicit", spec


def load_rows(run_dir: Path, split: str) -> list[dict]:
    from src import report

    try:
        return report.load_per_sample(run_dir, split)
    except FileNotFoundError:
        return []


def rank_rows(rows: list[dict], rank: str) -> list[dict]:
    """Rows sorted by ``rank``, worst first, keeping the CSV's own order as tie-break."""
    def key(row: dict):
        value = row.get(rank)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            value = float("-inf") if RANKS[rank] else float("inf")
        return -float(value) if RANKS[rank] else float(value)

    return sorted(rows, key=key)


def choose_ids(
    rows: list[dict],
    probs_dir: Path,
    spec: tuple[str, str | int],
    *,
    rank: str,
    seed: int,
    split: str = "test",
) -> list[str]:
    """The sample ids to draw, from the ranked per-sample table."""
    available = uncertainty.payload_ids(probs_dir)
    if not rows:
        if spec[0] == "random":
            rng = np.random.default_rng(seed)
            count = min(int(spec[1]), len(available))
            return sorted(rng.choice(available, size=count, replace=False).tolist())
        if spec[0] == "worst":
            return available[: int(spec[1])]
        return [token.strip() for token in str(spec[1]).split(",") if token.strip()]
    if spec[0] == "worst":
        return [row["sample_id"] for row in rank_rows(rows, rank)[: int(spec[1])]]
    if spec[0] == "random":
        rng = np.random.default_rng(seed)
        count = min(int(spec[1]), len(rows))
        picks = rng.choice(len(rows), size=count, replace=False)
        return sorted(rows[int(position)]["sample_id"] for position in picks)
    wanted = [token.strip() for token in str(spec[1]).split(",") if token.strip()]
    by_id = {row["sample_id"]: row for row in rows}
    by_index = {str(row["index"]): row for row in rows}
    resolved = []
    for token in wanted:
        row = by_id.get(token) or by_index.get(token)
        if row is None:
            raise SystemExit(f"no sample {token!r} in per_sample_{split}.csv; ids look like {available[:3]}")
        resolved.append(row["sample_id"])
    return resolved


def live_payload(args, sample_id: str) -> dict:
    """Run one sample through a checkpoint when no payload exists for it."""
    import torch

    from src.data import load_mask, read_band, to_tensor
    from src.datamodule import SegDataModule
    from src.lit_module import load_trained_module

    module, _ = load_trained_module(args.checkpoint, map_location="cpu")
    module = module.to(args.device)
    profile = get_profile(args.dataset)
    if args.data_root is not None:
        from dataclasses import replace

        profile = replace(profile, data_root=Path(args.data_root))
    datamodule = SegDataModule(
        profile=profile,
        batch_size=1,
        num_workers=0,
        channels=int(module.hparams.in_channels),
        augment=False,
        pin_memory=False,
    )
    samples = datamodule.samples(args.split)
    try:
        sample = next(item for item in samples if item.sample_id == sample_id)
    except StopIteration:
        raise SystemExit(f"no sample {sample_id!r} in the {args.split} split of dataset {profile.name!r}")
    raw = read_band(sample.image_path)
    target = load_mask(sample.label_path)
    tensor = to_tensor(raw, profile, int(module.hparams.in_channels))[None]
    with torch.no_grad():
        logits = module(tensor.to(args.device)).float().cpu()
    logits = logits[..., : raw.shape[0], : raw.shape[1]]
    return {
        uncertainty.PAYLOAD_PROBS: uncertainty.softmax_probs(logits[0].numpy()),
        uncertainty.PAYLOAD_TARGET: target,
        uncertainty.PAYLOAD_IMAGE: raw,
    }


def analyze(args, sample_id: str) -> dict:
    path = uncertainty.payload_path(args.probs_dir, sample_id)
    payload = uncertainty.load_payload(path) if path.is_file() else None
    if payload is None:
        if args.checkpoint is None:
            raise SystemExit(
                f"{path} does not exist; either evaluate the run with --save-probabilities or pass --checkpoint"
            )
        payload = live_payload(args, sample_id)
    meta = uncertainty.read_meta(args.probs_dir) if (args.probs_dir / "meta.json").is_file() else {}
    return uncertainty.analyze_sample(
        payload,
        class_names=meta.get("class_names", list(CLASS_NAMES)),
        channel_class_ids=meta.get("channel_class_ids"),
        sample_id=sample_id,
        min_area=args.min_area,
        entropy_threshold=meta.get("entropy_threshold", uncertainty.DEFAULT_ENTROPY_THRESHOLD),
        margin_threshold=meta.get("margin_threshold", uncertainty.DEFAULT_MARGIN_THRESHOLD),
    )


def parse_zoom(zoom: str | None) -> tuple[int, int, int, int] | None:
    if not zoom:
        return None
    parts = [int(value) for value in zoom.split(",")]
    if len(parts) != 4:
        raise SystemExit("--zoom needs four integers: y0,y1,x0,x1")
    return tuple(parts)  # type: ignore[return-value]


def print_table(rows: list[dict], rank: str, top: int) -> None:
    if not rows:
        print("no per_sample_*.csv; re-run src.evaluate to write one", flush=True)
        return
    columns = [
        "sample_id",
        "focus_dice",
        "frac_wrong",
        "frac_ambiguous",
        "frac_confident_wrong",
        "oil_px",
        "oil_wrong_px",
        "lookalike_px",
        "lookalike_wrong_px",
        "entropy_mean",
    ]
    present = [name for name in columns if name in rows[0]]
    print(f"ranked by {rank} ({'high' if RANKS[rank] else 'low'} first), top {top} of {len(rows)}", flush=True)
    print(" | ".join(present))
    for row in rank_rows(rows, rank)[:top]:
        cells = []
        for name in present:
            value = row.get(name)
            cells.append(value if isinstance(value, str) else f"{float(value):.4f}")
        print(" | ".join(cells))


def draw_samples(args, ids: list[str], output_dir: Path, zoom) -> None:
    directory = output_dir / "samples"
    for sample_id in ids:
        analysis = analyze(args, sample_id)
        pixels = analysis["pixels"]
        title = (
            f"{sample_id}: wrong {pixels['frac_wrong']:.3f} | ambiguous {pixels['frac_ambiguous']:.3f} | "
            f"confident-wrong {pixels['frac_confident_wrong']:.3f}"
        )
        save_uncertainty_panel(
            directory / f"{sample_id}.png",
            image=analysis["image"],
            target=analysis["target"],
            prediction=analysis["prediction_class"],
            categories=analysis["categories"],
            normalized_entropy=analysis["normalized_entropy"],
            margin=analysis["margin"],
            title=title + (f" | zoom {zoom}" if zoom else ""),
            crop=zoom,
        )
        if args.probabilities:
            figure = probability_figure(
                image=analysis["image"],
                target=analysis["target"],
                probs=analysis["probs"],
                title=title,
                crop=zoom,
                prediction=analysis["prediction_class"],
            )
            path = directory / f"{sample_id}_probabilities.png"
            figure.savefig(path, dpi=110, bbox_inches="tight")
            import matplotlib.pyplot as plt

            plt.close(figure)
    print(f"figures={len(ids)} -> {directory}", flush=True)


def run_objects(args, output_dir: Path) -> None:
    probs_dir = args.probs_dir
    ids = uncertainty.payload_ids(probs_dir)
    if not ids:
        raise SystemExit(f"no payloads in {probs_dir}; evaluate the run with --save-probabilities first")
    if args.limit > 0:
        ids = ids[: args.limit]
    analyses = []
    objects: list[dict] = []
    for sample_id in ids:
        analysis = analyze(args, sample_id)
        analyses.append(analysis)
        objects += analysis["objects"]
    budget = uncertainty.aggregate_pixels(analyses)
    summary = uncertainty.object_summary(objects)
    rows_path = uncertainty.rows_to_csv(objects, output_dir / f"objects_{args.split}.csv")
    write_objects_markdown(
        output_dir / "uncertainty_summary.md",
        budget=budget,
        summary=summary,
        split=args.split,
        run=str(args.run),
        samples=len(analyses),
        min_area=args.min_area,
    )
    import matplotlib.pyplot as plt

    for name, figure in (
        ("objects_area.png", object_area_figure(summary)),
        ("objects_boundary.png", object_boundary_figure(summary)),
    ):
        figure.savefig(output_dir / name, dpi=110, bbox_inches="tight")
        plt.close(figure)
    print(f"objects={len(objects)} -> {rows_path}", flush=True)
    print(f"summary -> {output_dir / 'uncertainty_summary.md'}", flush=True)


def write_objects_markdown(
    path: Path,
    *,
    budget: dict,
    summary: dict,
    split: str,
    run: str,
    samples: int,
    min_area: int,
) -> Path:
    lines = [
        f"# Uncertainty and region analysis - `{run}` ({split})",
        "",
        f"{samples} samples, objects of at least {min_area} px.",
        "",
        "## Split-level pixel budget",
        "",
        f"- {int(budget['pixels'])} pixels scored",
        f"- wrong: {budget['frac_wrong']:.4f}",
        f"- ambiguous (entropy >= threshold or margin <= threshold): {budget['frac_ambiguous']:.4f}",
        f"- **confidently wrong**: {budget['frac_confident_wrong']:.4f} "
        f"({int(budget['wrong_confident'])} px)",
        "",
        "| category | pixels | share |",
        "| --- | --- | --- |",
    ]
    for name in uncertainty.CATEGORY_NAMES:
        lines.append(f"| {name} | {int(budget[name])} | {budget[name] / max(budget['pixels'], 1):.4f} |")
    lines += ["", "## Objects", "", "| class | source | objects | unmatched | area px | wrong frac | boundary wrong | interior wrong |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for class_name, sources in summary["classes"].items():
        for source, entry in sources.items():
            lines.append(
                f"| {class_name} | {source} | {entry['objects']} | {entry['unmatched']} | {entry['area_px']} | "
                f"{entry['wrong_frac_weighted']:.4f} | {entry['boundary_wrong_rate']:.4f} | "
                f"{entry['interior_wrong_rate']:.4f} |"
            )
    lines += ["", "### Wrong fraction by object area", "", "| class | area range | objects | area px | wrong frac |", "| --- | --- | --- | --- | --- |"]
    for class_name, bands in summary["area_bins"].items():
        for band in bands:
            upper = "inf" if band["upper"] is None else f"{int(band['upper'])}"
            lines.append(
                f"| {class_name} | {int(band['lower'])}-{upper} | {band['objects']} | {band['area_px']} | "
                f"{band['wrong_frac_weighted']:.4f} |"
            )
    lines += ["", "### Largest confidently-wrong predicted objects", "", "| sample | class | area px | confidently wrong px | wrong frac | matched |", "| --- | --- | --- | --- | --- | --- |"]
    for row in summary["worst_objects"]:
        lines.append(
            f"| {row['sample_id']} | {row['class_name']} | {row['area_px']} | {row['confident_wrong_px']} | "
            f"{row['wrong_frac']:.3f} | {'yes' if row['matched'] else 'no'} |"
        )
    lines += [
        "",
        "## How to read this",
        "",
        "The four questions this table is meant to answer:",
        "",
        "1. **Specific objects?** Compare `wrong frac` between objects and the split-level",
        "   `frac_wrong`: if error is object-borne, a few large objects carry it.",
        "2. **Boundaries?** `boundary wrong` against `interior wrong`: a large ratio means the",
        "   error lives in the transition pixels, not in what the object is.",
        "3. **Size?** The area bins: if small objects dominate, the fix is resolution or",
        "   post-processing, not a new backbone.",
        "4. **Confidently wrong vs undecided?** The last table, plus the verdict maps in",
        "   `inspect/samples/`: a confident blob is a learned bias (e.g. look-alike swallowing",
        "   sea), an ambiguous one is a genuine look-alike ambiguity and needs labels or context.",
        "",
    ]
    path.write_text("\n".join(lines))
    return path


def main(argv=None) -> int:
    args = parse_args(argv)
    args.probs_dir, args.output_dir = resolve_dirs(args)
    if args.samples is None and not (args.table or args.objects):
        args.samples = "worst:8"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.run, args.split)

    if args.table:
        print_table(rows, args.rank, args.top)

    if args.samples is not None:
        ids = choose_ids(
            rows, args.probs_dir, parse_samples(args.samples), rank=args.rank, seed=args.seed, split=args.split
        )
        if ids:
            draw_samples(args, ids, args.output_dir, parse_zoom(args.zoom))
        else:
            print("nothing to draw: no payloads and no per_sample CSV", flush=True)

    if args.objects:
        run_objects(args, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
