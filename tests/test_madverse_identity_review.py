import unittest
from scripts.build_madverse_identity_review import build_identity_review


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


if __name__ == "__main__":
    unittest.main()
