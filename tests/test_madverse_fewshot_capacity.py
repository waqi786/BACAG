import unittest
from scripts.audit_madverse_fewshot_capacity import audit_capacity


class MadverseFewshotCapacityTests(unittest.TestCase):
    def test_arithmetic_capacity_is_not_claimed_as_product_disjoint(self):
        rows = [{"brand":"A"}] * 6 + [{"brand":"B"}] * 4 + [{"brand":"C"}]
        report = audit_capacity(rows, (1,3,5))
        self.assertEqual(report["n_source_leaf_groups"], 3)
        self.assertEqual(report["shots"]["1"]["eligible_leaf_groups"], 2)
        self.assertEqual(report["shots"]["3"]["eligible_leaf_groups"], 2)
        self.assertEqual(report["shots"]["5"]["eligible_leaf_groups"], 1)
        self.assertFalse(report["product_disjoint_evaluation_valid"])
        self.assertTrue(report["shots"]["5"]["not_product_disjoint"])

    def test_empty_shot_count_is_rejected(self):
        with self.assertRaises(ValueError):
            audit_capacity([{"brand":"A"}], (0,))


if __name__ == "__main__":
    unittest.main()
