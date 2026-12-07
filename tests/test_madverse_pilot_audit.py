import unittest
from pathlib import Path
from scripts.audit_madverse_pilot import audit


class MadversePilotAuditTests(unittest.TestCase):
    def test_counts_and_missing_paths_are_reported_without_semantic_inference(self):
        data = {
            "brand_a": [{
                "path": "missing/a.jpg",
                "layout_boxes": [{"x": 1, "y": 2, "w": 3, "h": 4}],
                "text_regions": [
                    {"x": 1, "y": 2, "w": 3, "h": 4, "confidence": 0.2},
                    {"x": 2, "y": 3, "w": 4, "h": 5, "confidence": 0.9},
                ],
            }]
        }
        report = audit(data, Path(".").resolve())
        self.assertEqual(report["images"], 1)
        self.assertEqual(report["generic_layout_boxes"], 1)
        self.assertEqual(report["ocr_text_regions"], 2)
        self.assertEqual(report["missing_source_images"], 1)
        self.assertEqual(report["semantic_ground_truth_regions"], 0)
        self.assertEqual(report["ocr_confidence"]["below_0_5"], 1)

    def test_invalid_geometry_is_flagged(self):
        data = {"brand_a": [{
            "path": "missing.jpg",
            "layout_boxes": [{"x": 0, "y": 0, "w": -1, "h": 2}],
            "text_regions": [],
        }]}
        report = audit(data, Path(".").resolve())
        self.assertEqual(report["invalid_layout_box_geometry"], 1)


if __name__ == "__main__":
    unittest.main()
