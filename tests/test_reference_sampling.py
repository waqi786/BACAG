import csv, tempfile, unittest
from pathlib import Path

from bacag.reference_sampling import (build_reference_triplets, load_ad_manifest, write_triplets,
    build_reference_sets, write_reference_sets)


class ReferenceSamplingTests(unittest.TestCase):
    def _manifest(self, root):
        rows = []
        # Each product has one support-only view and one target view. Support
        # images are never targets, preventing exact-reference target leakage.
        for brand in ("A", "B"):
            for product in ("p1", "p2", "p3", "p4", "p5", "p6", "p7"):
                for view, split in ((1, "train_support"), (2, "train")):
                    rows.append({
                        "image_path": f"{brand}/{product}_{view}.jpg",
                        "brand_id": brand,
                        "product_id": product,
                        "split": split,
                        "split_group": f"{brand}-{product}-view{view}",
                    })
        path = root / "manifest.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return path, rows

    def test_refs_are_independent_and_support_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows = self._manifest(root)
            records = load_ad_manifest(path)
            triplets = build_reference_triplets(records, "train", 19)
            self.assertEqual(len(triplets), sum(r["split"] == "train" for r in rows))
            for triplet in triplets:
                self.assertNotEqual(triplet.target.image_path, triplet.brand_reference.image_path)
                self.assertNotEqual(triplet.target.image_path, triplet.product_reference.image_path)
                self.assertEqual(triplet.brand_reference.brand_id, triplet.target.brand_id)
                self.assertNotEqual(triplet.brand_reference.product_id, triplet.target.product_id)
                self.assertEqual(triplet.product_reference.product_id, triplet.target.product_id)
                self.assertEqual(triplet.brand_reference.split, "train_support")
                self.assertEqual(triplet.product_reference.split, "train_support")

    def test_test_targets_only_use_support_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows = self._manifest(root)
            rows = [r for r in rows if not (r["brand_id"] == "A" and r["product_id"] in {"p1", "p2", "p3"})]
            for product in ("p1", "p2", "p3"):
                rows.append({
                    "image_path": f"A/{product}_support_test.jpg", "brand_id": "A", "product_id": product,
                    "split": "test_support", "split_group": f"A-{product}-test-support",
                })
                rows.append({
                    "image_path": f"A/{product}_test.jpg", "brand_id": "A", "product_id": product,
                    "split": "test", "split_group": f"A-{product}-test-target",
                })
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            triplets = build_reference_triplets(load_ad_manifest(path), "test", 5)
            self.assertEqual(len(triplets), 3)
            for triplet in triplets:
                self.assertEqual(triplet.target.split, "test")
                self.assertEqual(triplet.brand_reference.split, "test_support")
                self.assertEqual(triplet.product_reference.split, "test_support")

    def test_skips_targets_without_second_product_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows = self._manifest(root)
            rows = [r for r in rows if not (r["brand_id"] == "A" and r["product_id"] == "p3" and r["split"] == "train_support")]
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            trips = build_reference_triplets(load_ad_manifest(path), "train", 1)
            self.assertTrue(all(t.target.product_id != "p3" for t in trips if t.target.brand_id == "A"))

    def test_rejects_group_cross_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rows = self._manifest(root)
            rows.append({
                "image_path": "A/leak.jpg", "brand_id": "A", "product_id": "p1",
                "split": "test", "split_group": "A-p1-view1",
            })
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                load_ad_manifest(path)


    def test_rejects_global_source_group_leakage_across_brands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"image_path":"A/a.png","brand_id":"A","product_id":"p1","split":"train","split_group":"global-duplicate-1"},
                {"image_path":"B/b.png","brand_id":"B","product_id":"p2","split":"test","split_group":"global-duplicate-1"},
            ]
            path = root / "manifest.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "near-duplicate split-group leakage"):
                load_ad_manifest(path)

    def test_heldout_brand_uses_explicit_support_not_base_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for product in ("p1", "p2"):
                rows.extend([
                    {"image_path":f"base/{product}_train.jpg","brand_id":"BASE","product_id":product,"split":"train","split_group":f"base-{product}-train"},
                    {"image_path":f"held/{product}_support.jpg","brand_id":"HELD","product_id":product,"split":"heldout_support","split_group":f"held-{product}-support"},
                    {"image_path":f"held/{product}_query.jpg","brand_id":"HELD","product_id":product,"split":"heldout_brand","split_group":f"held-{product}-query"},
                ])
            path=root/"manifest.csv"
            with path.open("w",newline="",encoding="utf-8") as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
            trips=build_reference_triplets(load_ad_manifest(path),"heldout_brand",31)
            self.assertEqual(len(trips),2)
            for trip in trips:
                self.assertEqual(trip.brand_reference.split,"heldout_support")
                self.assertEqual(trip.product_reference.split,"heldout_support")
                self.assertEqual(trip.brand_reference.brand_id,"HELD")
                self.assertNotEqual(trip.brand_reference.product_id,trip.target.product_id)
                self.assertEqual(trip.product_reference.product_id,trip.target.product_id)


    def test_one_three_five_shot_sets_are_product_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path,_=self._manifest(root); records=load_ad_manifest(path)
            for shots in (1,3,5):
                sets=build_reference_sets(records,"train",shots,seed=44)
                self.assertTrue(sets)
                for item in sets:
                    self.assertEqual(len(item.brand_references),shots)
                    self.assertEqual(len({r.product_id for r in item.brand_references}),shots)
                    self.assertTrue(all(r.brand_id==item.target.brand_id for r in item.brand_references))
                    self.assertTrue(all(r.product_id!=item.target.product_id for r in item.brand_references))
                    self.assertEqual(item.product_reference.product_id,item.target.product_id)
                    self.assertNotEqual(item.product_reference.image_path,item.target.image_path)

    def test_kshot_manifest_keeps_reference_roles_separate(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path,_=self._manifest(root); records=load_ad_manifest(path)
            sets=build_reference_sets(records,"train",3,seed=12)
            out=root/"sets.csv"; write_reference_sets(sets,out)
            with out.open(encoding="utf-8",newline="") as stream:
                row=next(csv.DictReader(stream))
            self.assertEqual(len(json.loads(row["brand_reference_images"])),3)
            self.assertEqual(row["product_reference_product_id"],row["product_id"])
            self.assertNotIn(row["product_id"],json.loads(row["brand_reference_product_ids"]))

    def test_writes_triplet_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, _ = self._manifest(root)
            trips = build_reference_triplets(load_ad_manifest(path), "train", 2)
            out = root / "triplets.csv"
            write_triplets(trips, out)
            self.assertEqual(len(out.read_text().splitlines()), len(trips) + 1)


if __name__ == "__main__":
    unittest.main()
