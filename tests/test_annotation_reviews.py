import unittest
from scripts.validate_annotation_reviews import summarize, validate_pass


def review(review_id, annotator, box, text="headline"):
    return {
        "schema_version": "1.0", "review_id": review_id, "image_id": "img1",
        "annotator_id": annotator, "complete_classes": ["headline", "logo"],
        "regions": [
            {"region_id": "r1", "class": "headline", "bbox_xyxy_norm": box, "text": text},
            {"region_id": "r2", "class": "logo", "bbox_xyxy_norm": [0.1,0.1,0.2,0.2], "text": None},
        ],
    }


class AnnotationReviewTests(unittest.TestCase):
    def test_box_and_presence_agreement_summary(self):
        a = review("pass1", "ann1", [0.1,0.1,0.5,0.5])
        b = review("pass2", "ann2", [0.1,0.1,0.5,0.5])
        validate_pass(a); validate_pass(b)
        report = summarize([a,b])
        self.assertEqual(report["images_with_multiple_annotators"], 1)
        self.assertEqual(report["class_agreement"]["headline"]["mean_box_iou_when_both_present"], 1.0)
        self.assertEqual(report["class_agreement"]["headline"]["text_exact_match_rate"], 1.0)

    def test_presence_disagreement_is_counted(self):
        a = review("pass1", "ann1", [0.1,0.1,0.5,0.5])
        b = review("pass2", "ann2", [0.1,0.1,0.5,0.5])
        b["regions"] = [r for r in b["regions"] if r["class"] != "logo"]
        report = summarize([a,b])
        self.assertEqual(report["class_agreement"]["logo"]["presence_disagreements"], 1)

    def test_duplicate_annotator_for_image_is_rejected(self):
        a = review("pass1", "ann1", [0.1,0.1,0.5,0.5])
        b = review("pass2", "ann1", [0.1,0.1,0.5,0.5])
        with self.assertRaises(ValueError):
            summarize([a,b])


if __name__ == "__main__":
    unittest.main()
