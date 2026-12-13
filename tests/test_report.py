"""Tests for the analysis helpers used by the results notebook."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import report, summarize_seeds
from src.config import CLASS_NAMES


def write_run(
    root: Path, split: str = "test", focus: float = 0.42, num_images: int = 3, miou: float | None = None
) -> Path:
    """Write a minimal ``eval_<split>`` directory in the format src.evaluate produces."""
    directory = root / f"eval_{split}"
    directory.mkdir(parents=True, exist_ok=True)
    per_class = {
        name: {
            "dice": 0.5,
            "iou": 0.4,
            "precision": 0.6,
            "recall": 0.35,
            "f1": 0.45,
            "dice_dataset": 0.55,
            "iou_dataset": 0.42,
            "precision_dataset": 0.6,
            "recall_dataset": 0.35,
            "pixels": 1000,
            "images_present": 2,
        }
        for name in CLASS_NAMES
    }
    summary = {
        "per_class": per_class,
        "focus_dice": focus,
        "focus_dice_present": focus + 0.05,
        "focus_iou": 0.3,
        "macro_dice": 0.5,
        "macro_dice_present": 0.5,
        "micro_dice": 0.9,
        "micro_iou": 0.8,
        "num_images": num_images,
        "split": split,
        "class_names": list(CLASS_NAMES),
        "confusion": np.eye(5, dtype=int).tolist(),
        "pred_pixel_share": [0.9, 0.02, 0.03, 0.0, 0.05],
        "truth_pixel_share": [0.85, 0.06, 0.05, 0.0, 0.04],
    }
    # Summaries written before the M4D support have no `miou` key; None reproduces that.
    if miou is not None:
        summary["miou"] = miou
    (directory / f"summary_{split}.json").write_text(json.dumps(summary))

    header = "index,sample_id,mask_id,scene_id,focus_dice,gt_focus_px,pred_focus_px," + ",".join(
        f"dice_{name}" for name in CLASS_NAMES
    )
    lines = [header]
    for index in range(num_images):
        lines.append(
            f"{index},sample{index},mask{index},scene{index},{0.1 * index:.3f},100,{50 * index},"
            + ",".join("0.500" for _ in CLASS_NAMES)
        )
    (directory / f"per_sample_{split}.csv").write_text("\n".join(lines) + "\n")
    return root


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_summary_explains_how_to_create_it(self) -> None:
        with self.assertRaises(FileNotFoundError) as context:
            report.load_summary(self.root / "run", "test")
        self.assertIn("src.evaluate", str(context.exception))

    def test_summary_markdown_lists_every_class_and_the_headline(self) -> None:
        run = write_run(self.root / "run")
        summary = report.load_summary(run, "test")
        text = report.summary_markdown(summary, CLASS_NAMES)
        for name in CLASS_NAMES:
            self.assertIn(name, text)
        self.assertIn("0.4200", text)
        self.assertIn("| class | dice (present) | dice (pooled) |", text)

    def test_per_sample_parsing_and_ordering(self) -> None:
        run = write_run(self.root / "run", num_images=4)
        rows = report.load_per_sample(run, "test")
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["sample_id"], "sample0")
        self.assertEqual(rows[2]["index"], 2)
        self.assertIsInstance(rows[2]["index"], int)
        self.assertIsInstance(rows[2]["focus_dice"], float)
        self.assertIsInstance(rows[2]["gt_focus_px"], int)

        # focus_dice grows with the index, so the worst images are the lowest indices.
        worst = report.per_sample_markdown(rows, CLASS_NAMES, top_n=2, worst=True)
        self.assertIn("sample0", worst)
        self.assertIn("sample1", worst)
        self.assertNotIn("sample3", worst)

        best = report.per_sample_markdown(rows, CLASS_NAMES, top_n=1, worst=False)
        self.assertIn("sample3", best)
        self.assertNotIn("sample0", best)

    def test_compare_seeds_aggregates_runs(self) -> None:
        runs_root = self.root
        write_run(runs_root / "run_a", focus=0.4, num_images=2)
        write_run(runs_root / "run_b", focus=0.6, num_images=2)
        (runs_root / "ignored").mkdir()

        markdown, report_json = report.compare_seeds(runs_root, split="test", pattern="run_*")
        self.assertIn("run_a", markdown)
        self.assertIn("run_b", markdown)
        self.assertNotIn("ignored", markdown)
        self.assertAlmostEqual(report_json["focus_dice_mean"], 0.5, places=9)
        self.assertAlmostEqual(report_json["focus_dice_std"], 0.1, places=9)
        self.assertEqual(report_json["runs"], ["run_a", "run_b"])

    def test_compare_runs_reports_pooled_iou_and_miou(self) -> None:
        write_run(self.root / "run_a", focus=0.4, miou=0.60)
        write_run(self.root / "run_b", focus=0.6, miou=0.64)

        markdown, report_json = report.compare_runs([self.root / "run_a", self.root / "run_b"], split="test")

        self.assertAlmostEqual(report_json["miou_mean"], 0.62, places=9)
        self.assertAlmostEqual(report_json["per_class_iou_mean"]["oil"], 0.42, places=9)
        self.assertNotIn("runs_without_miou", report_json)
        self.assertIn("mIoU", markdown)

    def test_compare_runs_derives_miou_from_the_per_class_ious(self) -> None:
        """The peru summaries predate the `miou` key; their IoU columns still give mIoU."""
        write_run(self.root / "new", focus=0.4, miou=0.60)
        write_run(self.root / "old", focus=0.6)  # no `miou`, like everything before the M4D support

        markdown, report_json = report.compare_runs([self.root / "new", self.root / "old"], split="test")

        self.assertEqual(report_json["runs_with_derived_miou"], ["old"])
        self.assertNotIn("runs_without_miou", report_json)
        self.assertAlmostEqual(report_json["miou_mean"], (0.60 + 0.42) / 2, places=9)
        self.assertNotIn("n/a", markdown)

    def test_compare_runs_reports_nan_free_metrics_when_iou_is_absent(self) -> None:
        """A summary with no IoU at all must not turn the means into nan or break JSON."""
        write_run(self.root / "new", focus=0.4, miou=0.60)
        run_old = write_run(self.root / "old", focus=0.6)
        summary_path = run_old / "eval_test" / "summary_test.json"
        summary = json.loads(summary_path.read_text())
        for entry in summary["per_class"].values():
            del entry["iou_dataset"]
        summary_path.write_text(json.dumps(summary))

        markdown, report_json = report.compare_runs([self.root / "new", self.root / "old"], split="test")

        self.assertEqual(report_json["runs_without_miou"], ["old"])
        self.assertAlmostEqual(report_json["miou_mean"], 0.60, places=9)
        self.assertIn("n/a", markdown)
        json.dumps(report_json, allow_nan=False)  # nan would make the report invalid JSON

    def test_compare_seeds_requires_at_least_one_evaluated_run(self) -> None:
        with self.assertRaises(FileNotFoundError):
            report.compare_seeds(self.root, split="test", pattern="*")

    def test_panel_paths_are_empty_before_evaluation(self) -> None:
        run = write_run(self.root / "run")
        self.assertEqual(report.panel_paths(run, "test"), [])


class RunSelectionTests(unittest.TestCase):
    """The notebook / CLI entry points for choosing which runs to aggregate."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_run(self.root / "run_a", focus=0.4)
        write_run(self.root / "run_b", focus=0.6)
        (self.root / "not_evaluated").mkdir()
        write_run(self.root / "valonly", split="val")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_list_runs_skips_directories_without_a_summary(self) -> None:
        names = [run.name for run in report.list_runs(self.root, split="test", pattern="*")]
        self.assertEqual(names, ["run_a", "run_b"])  # not_evaluated has nothing, valonly is val

    def test_select_runs_by_name(self) -> None:
        runs = report.select_runs(self.root, names=["run_b", "run_a"], split="test")
        self.assertEqual([run.name for run in runs], ["run_b", "run_a"])  # caller's order is kept

    def test_select_runs_without_names_uses_the_pattern(self) -> None:
        runs = report.select_runs(self.root, names=None, split="test", pattern="run_*")
        self.assertEqual([run.name for run in runs], ["run_a", "run_b"])

    def test_unknown_name_lists_what_is_available(self) -> None:
        with self.assertRaises(FileNotFoundError) as context:
            report.select_runs(self.root, names=["nope"], split="test")
        message = str(context.exception)
        self.assertIn("nope", message)
        self.assertIn("run_a", message)

    def test_empty_selection_explains_what_to_do(self) -> None:
        with self.assertRaises(FileNotFoundError) as context:
            report.select_runs(self.root, names=None, split="test", pattern="nothing*")
        self.assertIn("src.evaluate", str(context.exception))

    def test_runs_overview_marks_splits_that_were_not_evaluated(self) -> None:
        text = report.runs_overview_markdown(self.root, pattern="*")
        self.assertIn("`run_a`", text)
        self.assertIn("`valonly`", text)
        self.assertIn("| - |", text)  # valonly has no test summary
        self.assertIn("0.6000", text)

    def test_compare_runs_matches_compare_seeds(self) -> None:
        runs = report.select_runs(self.root, names=["run_a", "run_b"], split="test")
        explicit_markdown, explicit_report = report.compare_runs(runs, split="test")
        glob_markdown, glob_report = report.compare_seeds(self.root, split="test", pattern="run_*")
        self.assertEqual(explicit_markdown, glob_markdown)
        self.assertEqual(explicit_report, glob_report)

    def test_compare_runs_rejects_an_empty_list(self) -> None:
        with self.assertRaises(ValueError):
            report.compare_runs([], split="test")


class SummarizeSeedsCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_run(self.root / "run_a", focus=0.4)
        write_run(self.root / "run_b", focus=0.6)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_named_runs_are_aggregated(self) -> None:
        output = self.root / "out.json"
        code = summarize_seeds.main(
            ["--runs-root", str(self.root), "--run", "run_b", "--split", "test", "--output", str(output)]
        )
        self.assertEqual(code, 0)
        payload = json.loads(output.read_text())
        self.assertEqual(payload["runs"], ["run_b"])
        self.assertAlmostEqual(payload["focus_dice_mean"], 0.6, places=9)

    def test_pattern_is_used_when_no_run_is_named(self) -> None:
        output = self.root / "out.json"
        summarize_seeds.main(
            ["--runs-root", str(self.root), "--pattern", "run_*", "--split", "test", "--output", str(output)]
        )
        payload = json.loads(output.read_text())
        self.assertEqual(payload["runs"], ["run_a", "run_b"])


class FigureTests(unittest.TestCase):
    """The notebook figures must render headless."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
        except ImportError:  # pragma: no cover
            raise unittest.SkipTest("matplotlib is not installed")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_summary_figures_render_to_file(self) -> None:
        run = write_run(self.root / "run", num_images=5)
        summary = report.load_summary(run, "test")
        rows = report.load_per_sample(run, "test")
        figures = {
            "confusion": report.confusion_figure(summary, CLASS_NAMES),
            "per_class": report.per_class_figure(summary, CLASS_NAMES),
            "focus": report.focus_distribution_figure(rows),
        }
        for name, figure in figures.items():
            target = self.root / f"{name}.png"
            figure.savefig(target)
            self.assertGreater(target.stat().st_size, 1000)

    def test_comparison_figure_renders(self) -> None:
        write_run(self.root / "run_a", focus=0.4)
        write_run(self.root / "run_b", focus=0.6)
        runs = report.select_runs(self.root, split="test")
        figure = report.comparison_figure(runs, split="test")
        path = self.root / "comparison.png"
        figure.savefig(path)
        self.assertGreater(path.stat().st_size, 1000)

    def test_sample_figure_renders(self) -> None:
        target = np.zeros((8, 8), dtype=np.int64)
        target[2:4, 2:4] = 1
        prediction = np.zeros((8, 8), dtype=np.int64)
        prediction[4:5, 4:5] = 2
        result = {
            "sample_id": "s0",
            "scene_id": "scene0",
            "raw": np.arange(64, dtype=np.uint8).reshape(8, 8) * 4,
            "target": target,
            "prediction": prediction,
            "metrics": {"focus_dice": 0.25},
        }
        figure = report.sample_figure(result, CLASS_NAMES)
        path = self.root / "sample.png"
        figure.savefig(path)
        self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
