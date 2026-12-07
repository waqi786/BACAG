import unittest
from scripts.audit_madverse_metadata import audit


class MadverseMetadataAuditTests(unittest.TestCase):
    def test_all_legacy_pilot_rows_match_unique_metadata(self):
        pilot = {"brand_x": [{"path": r"legacy\\brand_x\\one.jpg"}]}
        web = []
        adgal = [{
            "img_path": r"../Advert_Gallery\\brand_x\\one.jpg",
            "hier_annot": ["category", "subcategory", "brand_x"],
            "language": "english",
            "source": "newspaper",
            "ad_type": "product",
        }]
        report = audit(web, adgal, pilot)
        self.assertEqual(report["pilot_unique_metadata_matches"], 1)
        self.assertEqual(report["pilot_leaf_label_matches"], 1)
        self.assertFalse(report["image_bytes_verified"])
        self.assertFalse(report["stable_product_ids_available"])

    def test_ambiguous_basename_is_not_selected(self):
        pilot = {"brand_x": [{"path": "one.jpg"}]}
        rows = [
            {"img_path": "a/one.jpg", "hier_annot": ["x", "y", "brand_x"]},
            {"img_path": "b/one.jpg", "hier_annot": ["x", "y", "brand_x"]},
        ]
        report = audit([], rows, pilot)
        self.assertEqual(report["pilot_ambiguous_metadata_matches"], 1)
        self.assertEqual(report["pilot_unique_metadata_matches"], 0)


if __name__ == "__main__":
    unittest.main()
