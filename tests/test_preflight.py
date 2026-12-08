import json, subprocess, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / "scripts" / "preflight.py"


def run(manifest, image_root, *extra):
    return subprocess.run([sys.executable, str(PREFLIGHT), "--manifest", str(manifest),
                           "--image-root", str(image_root), "--require-annotations", *extra],
                          capture_output=True, text=True)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "images").mkdir()
        (self.tmp / "images" / "a.png").write_bytes(b"x")
        row = {"image_path": "images/a.png", "brand_id": "B1", "product_id": "P1", "split_group": "P1",
               "source_dataset": "test", "license_status": "fictional_generated",
               "annotation_status": "generator_ground_truth"}
        self.manifest = self.tmp / "m.jsonl"
        self.manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def test_generator_labels_blocked_by_default(self):
        result = run(self.manifest, self.tmp)
        self.assertEqual(result.returncode, 2)
        self.assertIn("license not cleared", result.stdout)

    def test_generator_labels_accepted_only_with_flag(self):
        result = run(self.manifest, self.tmp, "--allow-generator-labels")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('"generator_rows_accepted": 1', result.stdout)

    def test_uncleared_license_blocked_even_with_flag(self):
        row = json.loads(self.manifest.read_text())
        row["license_status"] = "not_cleared"
        self.manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
        result = run(self.manifest, self.tmp, "--allow-generator-labels")
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
