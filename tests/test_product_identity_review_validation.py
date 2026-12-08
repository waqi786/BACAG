import unittest
from scripts.validate_product_identity_reviews import validate_reviews


def row(**updates):
    value = {
        "image_id_a":"a", "image_id_b":"b",
        "reviewer_1_decision":"same_product", "reviewer_1_id":"r1",
        "reviewer_2_decision":"same_product", "reviewer_2_id":"r2",
        "adjudicated_decision":"same_product", "adjudicator_id":"",
        "normalized_brand_id":"brand-x", "same_product_id":"product-1",
        "campaign_or_near_duplicate_group_id":"",
        "evidence_reference":"catalog URL or packaging evidence",
    }
    value.update(updates)
    return value


class ProductIdentityReviewValidationTests(unittest.TestCase):

    def test_empty_review_file_is_not_valid(self):
        report = validate_reviews([])
        self.assertTrue(any("no identity review pairs" in e for e in report["errors"]))

    def test_agreed_same_product_requires_identity_and_evidence(self):
        report = validate_reviews([row()])
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["counts"]["same_product"], 1)

    def test_disagreement_requires_adjudicator(self):
        value = row(reviewer_2_decision="different_product")
        report = validate_reviews([value])
        self.assertTrue(any("requires adjudicator_id" in e for e in report["errors"]))
        value["adjudicator_id"] = "senior-reviewer"
        report = validate_reviews([value])
        self.assertEqual(report["errors"], [])

    def test_same_campaign_different_product_needs_campaign_evidence_not_product_id(self):
        value = row(
            reviewer_1_decision="same_campaign_different_product",
            reviewer_2_decision="same_campaign_different_product",
            adjudicated_decision="same_campaign_different_product",
            same_product_id="",
            campaign_or_near_duplicate_group_id="campaign-1",
        )
        report = validate_reviews([value])
        self.assertEqual(report["errors"], [])

    def test_uncertain_decision_cannot_assign_identity(self):
        value = row(
            reviewer_1_decision="uncertain",
            reviewer_2_decision="uncertain",
            adjudicated_decision="uncertain",
            normalized_brand_id="",
            same_product_id="",
            campaign_or_near_duplicate_group_id="",
        )
        report = validate_reviews([value])
        self.assertEqual(report["errors"], [])

    def test_duplicate_pair_is_rejected(self):
        report = validate_reviews([row(), row(image_id_a="b", image_id_b="a")])
        self.assertTrue(any("duplicate image pair" in e for e in report["errors"]))


    def test_conflicting_transitive_product_assignments_are_rejected(self):
        first = row()
        second = row(image_id_a="b", image_id_b="c", same_product_id="product-2")
        report = validate_reviews([first, second])
        self.assertTrue(any("conflicting brand/product assignments" in e for e in report["errors"]))

    def test_different_product_pair_cannot_contradict_existing_same_product_mapping(self):
        first = row()
        second = row(
            image_id_a="a", image_id_b="b",
            reviewer_1_decision="different_product",
            reviewer_2_decision="different_product",
            adjudicated_decision="different_product",
            same_product_id="",
            evidence_reference="",
        )
        report = validate_reviews([first, second])
        self.assertTrue(any("shares an existing product assignment" in e for e in report["errors"]))

    def test_adjudication_requires_two_reviewers(self):
        value = row(reviewer_2_decision="", reviewer_2_id="")
        report = validate_reviews([value])
        self.assertTrue(any("two completed independent reviews" in e for e in report["errors"]))


if __name__ == "__main__":
    unittest.main()
