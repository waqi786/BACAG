import unittest
import csv
import hashlib
import tempfile
from pathlib import Path
from scripts.build_madverse_identity_review import build_identity_review
from scripts.propose_product_identity_pairs import load_review_rows


class MadverseIdentityReviewTests(unittest.TestCase):
    def test_only_exact_hash_groups_are_prepopulated(self):
        rows = [
            {"relative_path":"a/1.jpg","sha256":"abc","brand":"Ford_Aspire","category":"vehicles","subcategory":"cars"},
            {"relative_path":"a/2.jpg","sha256":"abc","brand":"Ford_Aspire","category":"vehicles","subcategory":"cars"},
            {"relative_path":"b/1.jpg","sha256":"def","brand":"Ford_cars","category":"vehicles","subcategory":"cars"},
        ]
        review = build_identity_review(rows)
        self.assertEqual(len(review), 3)
        self.assertTrue(review[0]["exact_duplicate_group_id"].startswith("sha256_"))
        self.assertEqual(review[0]["normalized_brand_id"], "")
        self.assertEqual(review[0]["product_id"], "")
        self.assertEqual(review[0]["split_group_id"], "")
        self.assertEqual(review[2]["exact_duplicate_group_id"], "")


    def test_preserves_case_sensitive_extracted_archive_path(self):
        row = {
            "relative_path": "brand/img_01.jpg",
            "archive_member": "Advert_Gallery/Brand/IMG_01.JPG",
            "sha256": "abc",
            "brand": "Brand",
        }
        review = build_identity_review([row])[0]
        self.assertEqual(review["relative_path"], "Brand/IMG_01.JPG")
        self.assertEqual(review["normalized_relative_path"], "brand/img_01.jpg")

    def test_image_ids_are_deterministic(self):
        row = {"relative_path":"folder/ad.jpg","sha256":"abc"}
        self.assertEqual(build_identity_review([row])[0]["image_id"], build_identity_review([row])[0]["image_id"])

    def test_identity_loader_uses_exact_archive_member_and_checks_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "extracted"
            source = root / "Advert_Gallery" / "Brand" / "IMG_01.JPG"
            source.parent.mkdir(parents=True)
            payload = b"audited-source-image-bytes"
            source.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            review_csv = Path(tmp) / "identity_review.csv"
            fields = ["image_id", "relative_path", "archive_member", "source_leaf_label", "image_sha256"]
            with review_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({"image_id":"img-1", "relative_path":"Brand/IMG_01.JPG", "archive_member":"Advert_Gallery/Brand/IMG_01.JPG", "source_leaf_label":"Brand", "image_sha256":digest})
            rows = load_review_rows(review_csv, root)
            self.assertEqual(rows[0]["_absolute_path"], source.resolve())
            with review_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({"image_id":"img-1", "relative_path":"Brand/IMG_01.JPG", "archive_member":"Advert_Gallery/Brand/IMG_01.JPG", "source_leaf_label":"Brand", "image_sha256":"0" * 64})
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_review_rows(review_csv, root)

    def test_identity_loader_rejects_archive_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            review_csv = Path(tmp) / "identity_review.csv"
            fields = ["image_id", "relative_path", "archive_member", "source_leaf_label", "image_sha256"]
            with review_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({"image_id":"img-1", "relative_path":"x.jpg", "archive_member":"../outside.jpg", "source_leaf_label":"Brand", "image_sha256":""})
            with self.assertRaisesRegex(ValueError, "unsafe"):
                load_review_rows(review_csv, tmp)


if __name__ == "__main__":
    unittest.main()
