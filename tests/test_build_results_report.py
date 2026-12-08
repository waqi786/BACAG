import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_results_report.py"


def write_metrics(results, method, seed, iou):
    folder = results / "planner" / method
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"macro_mean": {"mean_iou_on_gt": iou, "f1": iou + 0.1, "precision": 0.5,
                              "recall": 0.5, "mean_center_error_on_gt": 0.2}}
    (folder / f"metrics_seed_{seed}.json").write_text(json.dumps(payload))


class ResultsReportTests(unittest.TestCase):
    def run_report(self, results):
        out = results / "tables_and_figures"
        subprocess.run([sys.executable, str(SCRIPT), "--results", str(results), "--output", str(out)],
                       check=True, capture_output=True, text=True)
        return out

    def test_pending_when_no_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            results.mkdir()
            out = self.run_report(results)
            text = (results / "RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("pending", text)
            self.assertFalse((out / "fig_planner_aggregation.jpg").exists())

    def test_reports_mean_sd_and_writes_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            for seed, iou in [(17, 0.40), (42, 0.44), (2026, 0.42)]:
                write_metrics(results, "attention", seed, iou)
            write_metrics(results, "mean", 17, 0.30)
            out = self.run_report(results)
            text = (results / "RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("0.4200 ± 0.0200 (n=3)", text)
            self.assertIn("0.3000 (n=1)", text)
            self.assertTrue((out / "fig_planner_aggregation.jpg").exists())
            csv_text = (out / "planner_aggregation_summary.csv").read_text()
            self.assertIn("attention,mean_iou_on_gt", csv_text)


if __name__ == "__main__":
    unittest.main()
