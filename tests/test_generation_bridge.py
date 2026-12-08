import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_generation_episodes as bge  # noqa: E402
import merge_text_into_predictions as mtp  # noqa: E402
import run_frozen_ocr as ro  # noqa: E402

EP_HEADER = ["query_id", "cluster_id", "method", "generation_status", "brand_crop", "product_crop",
             "brand_relevant_ids", "product_relevant_ids"]


class EpisodeTests(unittest.TestCase):
    def write(self, folder, rows):
        path = Path(folder) / "manifest.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=EP_HEADER)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_failed_generation_is_kept_with_missing_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, [
                {"query_id": "q1", "cluster_id": "b1", "method": "BACAG", "generation_status": "ok",
                 "brand_crop": "g/b.png", "product_crop": "g/p.png",
                 "brand_relevant_ids": "b1", "product_relevant_ids": "p1|p2"},
                {"query_id": "q2", "cluster_id": "b1", "method": "BACAG", "generation_status": "failed",
                 "brand_crop": "", "product_crop": "",
                 "brand_relevant_ids": "b1", "product_relevant_ids": "p1"},
            ])
            episodes = bge.build_episodes(path, [{"id": "b1", "path": "x"}], [{"id": "p1", "path": "y"}])
            self.assertEqual(len(episodes), 2)
            self.assertEqual(episodes[0]["product_relevant_ids"], ["p1", "p2"])
            self.assertIsNone(episodes[1]["brand_crop"])

    def test_empty_relevant_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, [
                {"query_id": "q1", "cluster_id": "b1", "method": "BACAG", "generation_status": "ok",
                 "brand_crop": "g/b.png", "product_crop": "g/p.png",
                 "brand_relevant_ids": "", "product_relevant_ids": "p1"}])
            with self.assertRaises(ValueError):
                bge.build_episodes(path, [], [])

    def test_duplicate_query_method_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = {"query_id": "q1", "cluster_id": "b1", "method": "BACAG", "generation_status": "ok",
                   "brand_crop": "g/b.png", "product_crop": "g/p.png",
                   "brand_relevant_ids": "b1", "product_relevant_ids": "p1"}
            path = self.write(tmp, [row, row])
            with self.assertRaises(ValueError):
                bge.build_episodes(path, [], [])


class OcrTests(unittest.TestCase):
    def test_rows_use_reference_and_engine_name_from_recogniser(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "img").mkdir()
            (root / "img" / "a.png").write_bytes(b"x")
            manifest = root / "ocr.csv"
            manifest.write_text("query_id,method,field,image_path,reference\nq1,BACAG,headline,img/a.png,Sale\n")
            rows = ro.run_manifest(manifest, root, "fake", lambda path: "Sale")
            self.assertEqual(rows, [{"query_id": "q1", "method": "BACAG", "field": "headline",
                                     "reference": "Sale", "ocr": "Sale", "ocr_engine": "fake"}])

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            root.mkdir()
            manifest = Path(tmp) / "ocr.csv"
            manifest.write_text("query_id,method,field,image_path,reference\nq1,M,h,../x.png,A\n")
            with self.assertRaises(ValueError):
                ro.run_manifest(manifest, root, "fake", lambda p: "")


class MergeTests(unittest.TestCase):
    def test_text_attached_only_where_ocr_exists(self):
        predictions = [{"query_id": "q1", "method": "BACAG", "brand": {}},
                       {"query_id": "q2", "method": "BACAG", "brand": {}}]
        ocr = [{"query_id": "q1", "method": "BACAG", "field": "headline", "reference": "Sale", "ocr": "Sale"}]
        merged = mtp.merge(predictions, ocr)
        self.assertEqual(merged[0]["text"], {"headline": {"reference": "Sale", "ocr": "Sale"}})
        self.assertNotIn("text", merged[1])

    def test_duplicate_field_is_rejected(self):
        ocr = [{"query_id": "q1", "method": "M", "field": "h", "reference": "a", "ocr": "a"},
               {"query_id": "q1", "method": "M", "field": "h", "reference": "a", "ocr": "b"}]
        with self.assertRaises(ValueError):
            mtp.merge([{"query_id": "q1", "method": "M"}], ocr)


if __name__ == "__main__":
    unittest.main()
