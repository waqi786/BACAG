import unittest
from scripts.build_madverse_taxonomy_review import build_review_queue


class MadverseTaxonomyReviewTests(unittest.TestCase):
    def test_groups_leaf_labels_but_does_not_infer_parent_brand(self):
        rows = [
            {"brand":"Ford_Aspire","category":"vehicles","subcategory":"four_wheelers","sha256":"a"},
            {"brand":"Ford_Aspire","category":"vehicles","subcategory":"four_wheelers","sha256":"a"},
            {"brand":"Ford_cars","category":"vehicles","subcategory":"four_wheelers","sha256":"b"},
        ]
        queue = build_review_queue(rows)
        self.assertEqual(len(queue), 2)
        aspire = next(r for r in queue if r["source_leaf_label"] == "Ford_Aspire")
        self.assertEqual(aspire["image_count"], 2)
        self.assertEqual(aspire["unique_sha256_count"], 1)
        self.assertEqual(aspire["candidate_parent_brand"], "")
        self.assertEqual(aspire["normalized_brand_id"], "")
        self.assertEqual(aspire["review_status"], "pending")

    def test_missing_leaf_label_is_explicit(self):
        queue = build_review_queue([{"category":"food"}])
        self.assertEqual(queue[0]["source_leaf_label"], "<missing_leaf_label>")


if __name__ == "__main__":
    unittest.main()
