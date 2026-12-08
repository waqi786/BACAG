import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scripts.propose_product_identity_pairs import load_review_rows, rank_candidate_pairs


class ProductIdentityCandidateTests(unittest.TestCase):
    def test_pairs_are_ranked_within_source_leaf_without_assigning_ids(self):
        rows = [
            {"image_id":"a","relative_path":"a.png","image_sha256":"aa","source_leaf_label":"leaf-1"},
            {"image_id":"b","relative_path":"b.png","image_sha256":"bb","source_leaf_label":"leaf-1"},
            {"image_id":"c","relative_path":"c.png","image_sha256":"cc","source_leaf_label":"leaf-2"},
        ]
        embeddings = np.asarray([[1,0],[0.99,0.01],[1,0]], dtype=np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        pairs = rank_candidate_pairs(rows, embeddings, top_k=2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["image_id_a"], pairs[0]["image_id_b"]), ("a","b"))
        self.assertEqual(pairs[0]["adjudicated_decision"], "")
        self.assertEqual(pairs[0]["reviewer_1_decision"], "")
        self.assertEqual(pairs[0]["reviewer_2_decision"], "")
        self.assertEqual(pairs[0]["same_product_id"], "")
        self.assertEqual(pairs[0]["source_leaf_label"], "leaf-1")

    def test_exact_duplicate_hashes_are_not_repeated_as_identity_candidates(self):
        rows = [
            {"image_id":"a","relative_path":"a.png","image_sha256":"same","source_leaf_label":"leaf"},
            {"image_id":"b","relative_path":"b.png","image_sha256":"same","source_leaf_label":"leaf"},
            {"image_id":"c","relative_path":"c.png","image_sha256":"other","source_leaf_label":"leaf"},
        ]
        embeddings = np.asarray([[1,0],[1,0],[0,1]], dtype=np.float32)
        pairs = rank_candidate_pairs(rows, embeddings, top_k=2)
        self.assertTrue(all({p["image_id_a"],p["image_id_b"]} != {"a","b"} for p in pairs))


    def test_review_manifest_cannot_escape_image_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "images"
            root.mkdir()
            outside = base / "outside.jpg"
            outside.write_bytes(b"not-an-image")
            manifest = base / "review.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["image_id","relative_path","source_leaf_label","image_sha256"])
                writer.writeheader()
                writer.writerow({"image_id":"x","relative_path":"../outside.jpg","source_leaf_label":"leaf","image_sha256":"x"})
            with self.assertRaisesRegex(ValueError, "unsafe archive_member/relative_path|escapes the declared image root"):
                load_review_rows(manifest, root)

    def test_similarity_threshold_filters_low_scoring_pairs(self):
        rows = [
            {"image_id":"a","relative_path":"a.png","image_sha256":"a","source_leaf_label":"leaf"},
            {"image_id":"b","relative_path":"b.png","image_sha256":"b","source_leaf_label":"leaf"},
        ]
        embeddings = np.asarray([[1,0],[0,1]], dtype=np.float32)
        self.assertEqual(rank_candidate_pairs(rows, embeddings, top_k=1, min_similarity=0.9), [])


if __name__ == "__main__":
    unittest.main()
