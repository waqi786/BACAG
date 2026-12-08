import unittest

from scripts.build_reference_conditioned_splits import build_splits


def make_rows(brand, products, groups_per_product):
    rows = []
    for product in products:
        for index in range(groups_per_product):
            rows.append({
                "image_path": f"{brand}/{product}/view_{index}.png",
                "brand_id": brand,
                "product_id": product,
                "split_group": f"{brand}-{product}-source-{index}",
            })
    return rows


class ReferenceConditionedSplitTests(unittest.TestCase):
    def test_seen_brand_products_are_disjoint_across_target_splits(self):
        rows = make_rows("A", [f"p{i}" for i in range(12)], 2)
        output, report = build_splits(rows, "seen_brand", seed=17, brand_shots=3)
        support = [r for r in output if r["split"].endswith("_support")]
        targets = [r for r in output if not r["split"].endswith("_support")]
        support_by_product = {r["product_id"]: r for r in support}
        target_split_by_product = {}
        for target in targets:
            self.assertIn(target["product_id"], support_by_product)
            self.assertNotEqual(target["split_group"], support_by_product[target["product_id"]]["split_group"])
            self.assertEqual(support_by_product[target["product_id"]]["split"], f'{target["split"]}_support')
            prior = target_split_by_product.setdefault(target["product_id"], target["split"])
            self.assertEqual(prior, target["split"])
        self.assertEqual(len({r["product_id"] for r in support}), 12)
        self.assertEqual(report["brand_capacity"]["A"]["target_products_by_split"]["validation"], 4)
        self.assertEqual(report["brand_capacity"]["A"]["target_products_by_split"]["test"], 4)
        self.assertGreaterEqual(len(support_by_product), 4)
        owners = {}
        for row in output:
            key = row["split_group"]
            self.assertNotIn(key, owners)
            owners[key] = row["split"]

    def test_unseen_brand_uses_support_only_for_both_reference_roles(self):
        rows = make_rows("BASE", [f"b{i}" for i in range(9)], 2)
        rows += make_rows("HELD", [f"h{i}" for i in range(6)], 2)
        output, report = build_splits(
            rows, "unseen_brand", seed=23, brand_shots=3, heldout_brands=["HELD"]
        )
        support = [r for r in output if r["split"].endswith("_support")]
        queries = [r for r in output if r["split"] == "heldout_brand"]
        support_products = {r["product_id"] for r in support if r["brand_id"] == "HELD" and r["split"] == "heldout_support"}
        held_support_by_product = {r["product_id"]: r for r in support if r["brand_id"] == "HELD" and r["split"] == "heldout_support"}
        self.assertEqual(len(queries), 6)
        self.assertEqual(len(support_products), 6)
        for query in queries:
            self.assertIn(query["product_id"], support_products)
            self.assertEqual(held_support_by_product[query["product_id"]]["split"], "heldout_support")
            self.assertGreaterEqual(len(support_products - {query["product_id"]}), 3)
        self.assertEqual(report["n_splits"]["test"], 0)
        self.assertEqual(report["brand_capacity"]["BASE"]["target_products_by_split"]["validation"], 4)

    def test_unseen_brand_fails_when_support_product_capacity_is_insufficient(self):
        rows = make_rows("BASE", [f"b{i}" for i in range(8)], 2)
        rows += make_rows("HELD", ["h0", "h1", "h2"], 2)
        with self.assertRaisesRegex(ValueError, "4 are required"):
            build_splits(rows, "unseen_brand", brand_shots=3, heldout_brands=["HELD"])

    def test_fails_when_too_few_products_can_supply_target_views(self):
        rows = make_rows("A", ["p0"], 4)
        rows += make_rows("A", ["p1", "p2", "p3", "p4", "p5"], 1)
        with self.assertRaisesRegex(ValueError, "at least 9 are required"):
            build_splits(rows, "seen_brand", brand_shots=1, min_query_products=3, min_train_products=3)

    def test_seen_brand_fails_closed_when_brand_has_too_few_support_products(self):
        rows = make_rows("A", ["p0", "p1", "p2"], 4)
        with self.assertRaisesRegex(ValueError, "4 are required"):
            build_splits(rows, "seen_brand", brand_shots=3)


if __name__ == "__main__":
    unittest.main()
