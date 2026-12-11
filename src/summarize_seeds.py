"""Aggregate evaluation summaries across seeds / runs.

    # every run matching a pattern
    python -m src.summarize_seeds --runs-root runs --pattern 'unetpp_r34_seed*' --split test
    # only the runs you name
    python -m src.summarize_seeds --run unetpp_r34_seed42 --run unetpp_r34_seed1 --split test

Prints a mean +- std table over the runs and writes ``summary_seeds_<split>.json``
next to them. Needs no GPU: it only reads ``eval_<split>/summary_<split>.json``.
``notebooks/summarize_seeds.ipynb`` does the same thing interactively.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import OUTPUT_ROOT
from src.report import compare_runs, select_runs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--pattern", type=str, default="*", help="glob over run directory names, e.g. 'unetpp_r34_seed*'")
    parser.add_argument(
        "--run",
        action="append",
        default=None,
        help="run directory name to include; repeatable. Overrides --pattern for the selection",
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=None, help="default: <runs-root>/summary_seeds_<split>.json")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    runs = select_runs(args.runs_root, names=args.run, split=args.split, pattern=args.pattern)
    print(f"runs: {', '.join(run.name for run in runs)}", flush=True)
    markdown, report = compare_runs(runs, split=args.split)
    print(markdown.replace("|", " ").replace("**", ""), flush=True)

    output = args.output or Path(args.runs_root) / f"summary_seeds_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({**report, "split": args.split, "pattern": args.pattern}, indent=2))
    print(f"written={output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
