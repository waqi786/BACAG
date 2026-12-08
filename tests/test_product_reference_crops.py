import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.build_product_reference_crops import build_crops, load_product_boxes


class ProductReferenceCropTests(unittest.TestCase):
    def _fixture(self, root, region_verification="adjudicated", top_verification="adjudicated"):
        Image.new("RGB", (100, 80), "white").save(root / "product_ad.jpg")
        annotation = {
            "schema_version":"1.0", "image_id":"product-ad-1",
            "image_path":"product_ad.jpg", "image_width":100, "image_height":80,
            "verification":top_verification,
            "regions":[{
                "region_id":"r1", "class":"product",
                "bbox_xyxy_norm":[0.2,0.25,0.8,0.75],
                "verification":region_verification,
            }],
        }
        annotations = root / "semantic.jsonl"
        annotations.write_text(json.dumps(annotation) + "\n", encoding="utf-8")
        triplets = root / "triplets.csv"
        with triplets.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "target_image","product_reference_image","product_reference_product_id","target_split"
            ])
            writer.writeheader()
            writer.writerow({
                "target_image":"target.jpg","product_reference_image":"product_ad.jpg",
                "product_reference_product_id":"p1","target_split":"test",
            })
        return annotations, triplets

    def test_builds_crop_only_from_adjudicated_product_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            annotations,triplets=self._fixture(root)
            output=root/"refs"/"test_with_crops.csv"
            report=build_crops(triplets,annotations,root,root/"derived"/"product_crops",output)
            with output.open(newline="",encoding="utf-8") as stream:
                row=next(csv.DictReader(stream))
            crop_path=root/row["product_reference_crop_path"]
            self.assertTrue(crop_path.is_file())
            with Image.open(crop_path) as crop:
                self.assertLess(crop.width,100)
                self.assertLess(crop.height,80)
            self.assertEqual(report["unique_product_reference_crops"],1)
            self.assertEqual(len(row["product_reference_crop_sha256"]),64)

    def test_rejects_unverified_product_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            annotations,triplets=self._fixture(root,region_verification="single_annotator")
            with self.assertRaisesRegex(ValueError,"product region is not independently verified"):
                build_crops(triplets,annotations,root,root/"derived"/"crops",root/"out.csv")

    def test_rejects_unverified_parent_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            annotations,triplets=self._fixture(root,top_verification="single_annotator")
            with self.assertRaisesRegex(ValueError,"image annotation is not verified"):
                build_crops(triplets,annotations,root,root/"derived"/"crops",root/"out.csv")

    def test_rejects_multiple_product_regions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            annotations,triplets=self._fixture(root)
            row=json.loads(annotations.read_text())
            row["regions"].append({
                "region_id":"r2","class":"product",
                "bbox_xyxy_norm":[0.1,0.1,0.3,0.3],
                "verification":"adjudicated",
            })
            annotations.write_text(json.dumps(row)+"\n")
            with self.assertRaisesRegex(ValueError,"exactly one product region"):
                build_crops(triplets,annotations,root,root/"derived"/"crops",root/"out.csv")


if __name__ == "__main__":
    unittest.main()
