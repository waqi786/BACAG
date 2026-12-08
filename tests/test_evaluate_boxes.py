import unittest
from scripts.evaluate_boxes import evaluate, iou, per_image_metric_rows


class BoxEvaluationTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0,0,1,1],[0,0,1,1]),1.0)
        self.assertEqual(iou(None,[0,0,1,1]),0.0)

    def test_presence_precision_recall_and_cluster_bootstrap(self):
        rows=[]
        # Two positives: one correct, one missed; one reviewed absent: one FP.
        rows.extend([
            {"image_id":"a","class":"logo","gt":[0,0,.2,.2],"pred":[0,0,.2,.2],"presence_score":.9},
            {"image_id":"b","class":"logo","gt":[.1,.1,.3,.3],"pred":None,"presence_score":.1},
            {"image_id":"c","class":"logo","gt":None,"pred":[.5,.5,.7,.7],"presence_score":.8},
        ])
        report=evaluate(rows,bootstrap=200,seed=7)
        m=report["classes"]["logo"]
        self.assertEqual(m["tp"],1)
        self.assertEqual(m["fp"],1)
        self.assertEqual(m["fn"],1)
        self.assertAlmostEqual(m["precision"],.5)
        self.assertAlmostEqual(m["recall"],.5)
        self.assertIn("precision",m["bootstrap_95ci"])
        self.assertEqual(report["n_images"],3)

    def test_brand_cluster_bootstrap_resamples_independent_brands(self):
        rows = [
            {"image_id":"a1","brand_id":"A","product_id":"A1","class":"product","gt":[0,0,.5,.5],"pred":[0,0,.5,.5],"presence_score":.9},
            {"image_id":"a2","brand_id":"A","product_id":"A2","class":"product","gt":[0,0,.5,.5],"pred":[0,0,.5,.5],"presence_score":.9},
            {"image_id":"b1","brand_id":"B","product_id":"B1","class":"product","gt":[0,0,.5,.5],"pred":[0,0,.4,.4],"presence_score":.9},
        ]
        report = evaluate(rows, bootstrap=100, seed=11, bootstrap_unit="brand")
        self.assertEqual(report["bootstrap_unit"], "brand")
        self.assertEqual(report["n_clusters"], 2)
        self.assertEqual(report["classes"]["product"]["n_clusters"], 2)
        self.assertIn("macro_mean", report)

    def test_brand_bootstrap_rejects_missing_brand_identity(self):
        rows = [
            {"image_id":"a","class":"logo","gt":[0,0,.2,.2],"pred":[0,0,.2,.2],"presence_score":.9},
            {"image_id":"b","class":"logo","gt":[0,0,.2,.2],"pred":[0,0,.2,.2],"presence_score":.9},
        ]
        with self.assertRaisesRegex(ValueError, "requires non-empty brand_id"):
            evaluate(rows, bootstrap=100, bootstrap_unit="brand")

    def test_duplicate_image_class_is_rejected(self):
        row={"image_id":"a","class":"product","gt":[0,0,.5,.5],"pred":[0,0,.5,.5],"presence_score":.9}
        with self.assertRaises(ValueError):
            evaluate([row,row],bootstrap=100)

    def test_requires_multiple_images_for_cluster_bootstrap(self):
        row={"image_id":"a","class":"product","gt":[0,0,.5,.5],"pred":[0,0,.5,.5],"presence_score":.9}
        with self.assertRaises(ValueError):
            evaluate([row],bootstrap=100)

    def test_per_image_rows_are_exported_for_paired_cluster_comparison(self):
        rows=[
          {"image_id":"q1","brand_id":"B1","class":"product","gt":[0,0,.5,.5],"pred":[0,0,.5,.5],"presence_score":.9},
          {"image_id":"q1","brand_id":"B1","class":"logo","gt":None,"pred":[.6,.6,.8,.8],"presence_score":.9},
        ]
        output=per_image_metric_rows(rows,cluster_field="brand_id",method="attention")
        values={r["metric"]:r["value"] for r in output}
        self.assertAlmostEqual(values["layout_macro_f1"],.5)
        self.assertAlmostEqual(values["layout_macro_mean_iou_on_gt"],1.0)
        self.assertTrue(all(r["cluster_id"]=="B1" and r["method"]=="attention" for r in output))

    def test_per_image_export_rejects_inconsistent_cluster_ids(self):
        rows=[
          {"image_id":"q1","brand_id":"B1","class":"product","gt":[0,0,.5,.5],"pred":[0,0,.5,.5],"presence_score":.9},
          {"image_id":"q1","brand_id":"B2","class":"logo","gt":None,"pred":None,"presence_score":.1},
        ]
        with self.assertRaisesRegex(ValueError,"expected exactly one brand_id"):
            per_image_metric_rows(rows,cluster_field="brand_id")


if __name__=="__main__":
    unittest.main()
