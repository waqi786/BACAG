import tempfile, unittest
from pathlib import Path
from PIL import Image
from scripts.reconcile_madverse_pilot import reconcile


class MadverseReconciliationTests(unittest.TestCase):
    def test_unique_basename_match_is_provisional(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            Image.new("RGB", (20, 10)).save(root / "nested" / "ad_1.jpg")
            data = {"brand_x": [{"path": r"old\\brand_x\\ad_1.jpg"}]}
            rows = reconcile(data, root)
            self.assertEqual(rows[0]["match_status"], "unique_basename_match")
            self.assertEqual(rows[0]["width"], 20)
            self.assertEqual(rows[0]["brand_identity_status"], "inherited_unverified")
            self.assertEqual(rows[0]["product_id"], "")

    def test_ambiguous_matches_are_not_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("a", "b"):
                (root / folder).mkdir()
                Image.new("RGB", (4, 4)).save(root / folder / "same.png")
            rows = reconcile({"brand_x": [{"path": "same.png"}]}, root)
            self.assertEqual(rows[0]["match_status"], "ambiguous_basename")
            self.assertEqual(rows[0]["matched_image_path"], "")


if __name__ == "__main__":
    unittest.main()
