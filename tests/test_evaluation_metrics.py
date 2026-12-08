import unittest
from bacag.evaluation import (
    text_metrics, retrieval_metrics, box_iou, generalized_box_iou,
    normalized_center_error, layout_constraint_violations,
)

class EvaluationMetricTests(unittest.TestCase):
    def test_text_metrics_normalize_unicode_and_whitespace(self):
        result=text_metrics("Cafe\u0301  now", "Café now")
        self.assertEqual(result["exact_match"],1.0)
        self.assertEqual(result["cer"],0.0)
        self.assertEqual(result["wer"],0.0)
    def test_text_metrics_detect_errors(self):
        result=text_metrics("Shop now", "Shop new")
        self.assertGreater(result["cer"],0.0)
        self.assertGreater(result["wer"],0.0)
    def test_retrieval_metrics(self):
        result=retrieval_metrics(["wrong","p2","p1"],{"p1","p2"},ks=(1,2,3))
        self.assertEqual(result["recall_at_1"],0.0)
        self.assertEqual(result["recall_at_2"],0.5)
        self.assertEqual(result["recall_at_3"],1.0)
        self.assertAlmostEqual(result["average_precision"],(1/2+2/3)/2)
    def test_retrieval_requires_unique_gallery_and_positive(self):
        with self.assertRaises(ValueError): retrieval_metrics(["a","a"],{"a"})
        with self.assertRaises(ValueError): retrieval_metrics(["a"],set())
    def test_box_geometry(self):
        a=[.1,.1,.5,.5]; b=[.3,.3,.7,.7]
        self.assertAlmostEqual(box_iou(a,b),1/7)
        self.assertLess(generalized_box_iou(a,b),box_iou(a,b))
        self.assertGreater(normalized_center_error(a,b),0)
    def test_layout_constraints_report_safe_margin_and_overlap(self):
        regions={"product":[.01,.2,.5,.8],"headline":[.2,.1,.6,.3]}
        issues=layout_constraint_violations(regions,safe_margin=.03,max_overlap=.01)
        self.assertTrue(any(x["type"]=="safe_margin" for x in issues))
        self.assertTrue(any(x["type"]=="protected_overlap" for x in issues))
    def test_invalid_box_rejected(self):
        with self.assertRaises(ValueError): box_iou([0,0,2,1],[0,0,1,1])

if __name__=="__main__": unittest.main()
