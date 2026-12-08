import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import auto_annotate as aa  # noqa: E402


def make_image(path, size=(400, 600)):
    from PIL import Image

    Image.new("RGB", size, (255, 255, 255)).save(path)


def fake_detector(detections):
    def detect(_path):
        return detections
    return detect


def quad(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class AutoAnnotateTests(unittest.TestCase):
    def test_headline_cta_and_body_are_assigned(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "ad.png"
            make_image(img)
            detections = [
                (quad(20, 20, 380, 120), "BIG SALE", 0.9),
                (quad(20, 300, 200, 340), "Shop now", 0.8),
                (quad(20, 500, 380, 530), "Terms apply", 0.7),
            ]
            record = aa.annotate_image(img, "ad.png", fake_detector(detections), None)
            classes = {r["text"]: r["class"] for r in record["regions"]}
            self.assertEqual(classes["BIG SALE"], "headline")
            self.assertEqual(classes["Shop now"], "call_to_action")
            self.assertEqual(classes["Terms apply"], "body_copy")
            self.assertEqual(record["verification"], "unverified")
            self.assertEqual(record["complete_classes"], [])
            self.assertTrue(all(r["verification"] == "unverified" for r in record["regions"]))

    def test_product_region_from_saliency_is_normalised(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "ad.png"
            make_image(img)
            saliency = lambda path, boxes: (100, 200, 300, 500)
            record = aa.annotate_image(img, "ad.png", fake_detector([]), saliency)
            product = [r for r in record["regions"] if r["class"] == "product"]
            self.assertEqual(len(product), 1)
            self.assertEqual(product[0]["bbox_xyxy_norm"], [0.25, 0.3333, 0.75, 0.8333])

    def test_unreviewed_output_is_blocked_by_validator_until_classes_are_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "img").mkdir()
            make_image(root / "img" / "ad.png")
            record = aa.annotate_image(root / "img" / "ad.png", "img/ad.png",
                                       fake_detector([(quad(20, 20, 380, 120), "SALE", 0.9)]), None)
            ann = root / "ann.jsonl"
            ann.write_text(json.dumps(record) + "\n", encoding="utf-8")
            report = root / "report.json"
            proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_annotations.py"),
                                   "--annotations", str(ann), "--dataset-root", str(root),
                                   "--report", str(report)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            errors = json.loads(report.read_text())["errors"]
            self.assertTrue(errors and all(e["error"].startswith("region_class_not_marked_complete") for e in errors))

    def test_cta_pattern_matches_common_phrases(self):
        self.assertTrue(aa.CTA_PATTERN.search("Order online today"))
        self.assertFalse(aa.CTA_PATTERN.search("Cotton shirts"))


if __name__ == "__main__":
    unittest.main()
