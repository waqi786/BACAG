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
    def test_seen_brand_split_has_train_product_refs_for_val_and_test(self):
        rows = make_rows("A", [f"p{i}" for i in range(6)], 4)
        output, report = build_splits(rows, "seen_brand", seed=17, brand_shots=3)
        train = [r for r in output if r["split"] == "train"]
        train_groups = {(r["brand_id"], r["product_id"], r["split_group"]) for r in train}
        train_products = {(r["brand_id"], r["product_id"]) for r in train}
        for query in (r for r in output if r["split"] in {"validation", "test"}):
            self.assertIn((query["brand_id"], query["product_id"]), train_products)
            self.assertGreaterEqual(
                sum(1 for b, p, _ in train_groups if b == query["brand_id"] and p == query["product_id"]),
                2,
            )
            self.assertGreaterEqual(
                len({p for b, p, _ in train_groups if b == query["brand_id"] and p != query["product_id"]}),
                3,
            )
        owners = {}
        for row in output:
            key = (row["brand_id"], row["split_group"])
            self.assertNotIn(key, owners)
            owners[key] = row["split"]
        self.assertEqual(report["n_splits"]["validation"], 6)
        self.assertEqual(report["n_splits"]["test"], 6)

    def test_unseen_brand_has_explicit_support_and_query_views(self):
        rows = make_rows("BASE", [f"b{i}" for i in range(6)], 3)
        rows += make_rows("HELD", [f"h{i}" for i in range(6)], 2)
        output, report = build_splits(
            rows, "unseen_brand", seed=23, brand_shots=3, heldout_brands=["HELD"]
        )
        support = [r for r in output if r["split"] == "support"]
        queries = [r for r in output if r["split"] == "heldout_brand"]
        self.assertEqual(len(queries), 6)
        support_products = {r["product_id"] for r in support}
        for query in queries:
            self.assertIn(query["product_id"], support_products)
            self.assertGreaterEqual(
                len(support_products - {query["product_id"]}), 3
            )
        self.assertTrue(all(r["split"] in {"train", "validation", "support", "heldout_brand"} for r in output))
        self.assertEqual(report["n_splits"]["test"], 0)
        self.assertGreater(report["n_splits"]["validation"], 0)

    def test_unseen_brand_fails_when_few_shot_support_capacity_is_insufficient(self):
        rows = make_rows("BASE", [f"b{i}" for i in range(3)], 3)
        rows += make_rows("HELD", ["h0", "h1", "h2"], 2)
        with self.assertRaisesRegex(ValueError, "4 are required"):
            build_splits(rows, "unseen_brand", brand_shots=3, heldout_brands=["HELD"])


    def test_fails_when_brand_has_too_few_independent_query_products(self):
        rows = make_rows("A", ["p0", "p1", "p2", "p3", "p4", "p5"], 1)
        rows += make_rows("A", ["p0"], 3)
        with self.assertRaisesRegex(ValueError, "at least 3 are required"):
            build_splits(rows, "seen_brand", brand_shots=1, min_query_products=3)

    def test_seen_brand_fails_closed_when_brand_has_too_few_products(self):
        rows = make_rows("A", ["p0", "p1", "p2"], 4)
        with self.assertRaisesRegex(ValueError, "4 are required"):
            build_splits(rows, "seen_brand", brand_shots=3)


if __name__ == "__main__":
    unittest.main()
