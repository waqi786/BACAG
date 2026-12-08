import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class BrandDisjointSplitTests(unittest.TestCase):
    def _run(self, rows):
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        manifest = root / "manifest.jsonl"
        output = root / "splits.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "scripts/make_brand_disjoint_splits.py", str(manifest),
             "--output", str(output), "--seed", "11", "--test-ratio", "0.2",
             "--validation-ratio", "0.2"],
            capture_output=True, text=True,
        )
        return tmp, proc, output

    def test_creates_brand_disjoint_split_when_global_groups_are_unique(self):
        rows = [
            {"image_id": f"i{i}", "image_path": f"i{i}.png",
             "brand_id": f"B{i}", "split_group": f"G{i}"}
            for i in range(3)
        ]
        tmp, proc, output = self._run(rows)
        try:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            splits = [json.loads(line)["split"] for line in output.read_text().splitlines()]
            self.assertEqual(set(splits), {"train", "validation", "test"})
        finally:
            tmp.cleanup()

    def test_rejects_global_source_group_crossing_brand_partitions(self):
        rows = [
            {"image_id": f"i{i}", "image_path": f"i{i}.png",
             "brand_id": f"B{i}", "split_group": "same-global-campaign"}
            for i in range(3)
        ]
        tmp, proc, _ = self._run(rows)
        try:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Global source/near-duplicate groups cross splits", proc.stderr)
        finally:
            tmp.cleanup()

    def test_rejects_missing_global_source_group(self):
        rows = [
            {"image_id": f"i{i}", "image_path": f"i{i}.png",
             "brand_id": f"B{i}", "split_group": f"G{i}" if i else ""}
            for i in range(3)
        ]
        tmp, proc, _ = self._run(rows)
        try:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Missing global split_group IDs", proc.stderr)
        finally:
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
