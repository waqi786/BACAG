import unittest
import numpy as np
from scripts.build_identity_retrieval_predictions import rank_gallery

class IdentityRankingTests(unittest.TestCase):
    def test_ranked_ids_follow_cosine_similarity(self):
        query=np.array([1.,0.])
        gallery=np.array([[0.,1.],[1.,0.],[.8,.2]])
        result=rank_gallery(query,gallery,["wrong","exact","near"])
        self.assertEqual([x["id"] for x in result],["exact","near","wrong"])
        self.assertAlmostEqual(result[0]["score"],1.0)
    def test_duplicate_gallery_ids_rejected(self):
        with self.assertRaisesRegex(ValueError,"unique"):
            rank_gallery(np.array([1.,0.]),np.array([[1.,0.],[0.,1.]]),["x","x"])
    def test_empty_gallery_rejected(self):
        with self.assertRaises(ValueError):
            rank_gallery(np.array([1.,0.]),np.empty((0,2)),[])

if __name__=="__main__": unittest.main()
