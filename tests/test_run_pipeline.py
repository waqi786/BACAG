import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_pipeline as rp  # noqa: E402


def base_config(results="results"):
    return {"curated_manifest": "data/manifest.csv", "image_root": "data/raw",
            "annotations": "data/ann.jsonl", "workspace": "ws", "results_dir": results,
            "seeds": [17], "split_seed": 1}


class PipelineHelperTests(unittest.TestCase):
    def test_filter_annotations_keeps_only_listed_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "a.jsonl"
            src.write_text("\n".join(json.dumps({"image_path": p}) for p in ["x.png", "y.png", "z.png"]) + "\n")
            out = Path(tmp) / "out" / "b.jsonl"
            kept = rp.filter_annotations(src, {"x.png", "z.png"}, out)
            self.assertEqual(kept, 2)
            names = [json.loads(line)["image_path"] for line in out.read_text().splitlines()]
            self.assertEqual(names, ["x.png", "z.png"])

    def test_split_image_paths_reads_target_split_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["image_path", "split"])
                writer.writeheader()
                writer.writerows([
                    {"image_path": "a.png", "split": "train"},
                    {"image_path": "b.png", "split": "validation"},
                    {"image_path": "c.png", "split": "train_support"},
                ])
            self.assertEqual(rp.split_image_paths(path, "train"), {"a.png"})
            self.assertEqual(rp.split_image_paths(path, "validation"), {"b.png"})

    def test_fingerprint_changes_when_directory_content_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "d"
            folder.mkdir()
            (folder / "f.jsonl").write_text("one")
            before = rp.fingerprint([folder])
            (folder / "f.jsonl").write_text("two")
            self.assertNotEqual(before, rp.fingerprint([folder]))

    def test_fingerprint_marks_missing_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(rp.fingerprint([Path(tmp) / "nope"]), rp.fingerprint([Path(tmp) / "nope"]))


class PipelineGateTests(unittest.TestCase):
    def test_missing_manifest_blocks_and_writes_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = rp.Pipeline(base_config(), root, force=False).run()
            self.assertEqual(code, 2)
            status = (root / "results" / "STATUS.md").read_text(encoding="utf-8")
            self.assertIn("data_gate | blocked", status)
            self.assertIn("curated manifest", status)
            state = json.loads((root / "results" / "stage_state" / "data_gate.json").read_text())
            self.assertEqual(state["status"], "blocked")

    def test_blocked_stage_is_rerun_not_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rp.Pipeline(base_config(), root, force=False).run()
            pipeline = rp.Pipeline(base_config(), root, force=False)
            pipeline.run()
            self.assertEqual(pipeline.outcomes[0].status, "blocked")

    def test_successful_stage_is_skipped_when_inputs_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipeline = rp.Pipeline(base_config(), root, force=False)
            pipeline.stage("demo", [], [], lambda: "done")
            again = rp.Pipeline(base_config(), root, force=False)
            again.stage("demo", [], [], lambda: self.fail("should not run"))
            self.assertEqual(again.outcomes[0].status, "skipped (up to date)")

    def test_config_requires_core_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps({"curated_manifest": "x"}))
            with self.assertRaises(SystemExit):
                rp.load_config(path)


if __name__ == "__main__":
    unittest.main()
