import unittest
from scripts.compare_paired_metrics import compare, holm_adjust

class PairedMetricTests(unittest.TestCase):
    def _rows(self):
        rows=[]
        for c in range(4):
            for q in range(2):
                base=.4+c*.01+q*.005
                rows.extend([
                  {"query_id":f"{c}-{q}","cluster_id":f"brand-{c}","method":"base","metric":"brand_recall","value":base},
                  {"query_id":f"{c}-{q}","cluster_id":f"brand-{c}","method":"BACAG","metric":"brand_recall","value":base+.1}])
        return rows
    def test_positive_improvement_and_reproducibility(self):
        a=compare(self._rows(),"base","BACAG",bootstrap=500,permutations=500,seed=9)
        b=compare(self._rows(),"base","BACAG",bootstrap=500,permutations=500,seed=9)
        item=a["comparisons"][0]
        self.assertAlmostEqual(item["mean_paired_improvement"],.1)
        self.assertEqual(item["cluster_bootstrap_95ci"],b["comparisons"][0]["cluster_bootstrap_95ci"])
        self.assertLessEqual(item["holm_adjusted_p"],1.0)
    def test_lower_is_better_direction(self):
        rows=[]
        for c in range(3):
            rows += [
              {"query_id":str(c),"cluster_id":str(c),"method":"base","metric":"cer","value":.2},
              {"query_id":str(c),"cluster_id":str(c),"method":"BACAG","metric":"cer","value":.1}]
        out=compare(rows,"base","BACAG",direction="lower",bootstrap=200,permutations=200)
        self.assertAlmostEqual(out["comparisons"][0]["mean_paired_improvement"],.1)
    def test_duplicate_rows_rejected(self):
        row={"query_id":"q","cluster_id":"c","method":"m","metric":"x","value":1}
        with self.assertRaisesRegex(ValueError,"duplicate"):
            compare([row,row],"m","n",bootstrap=100,permutations=100)
    def test_holm_adjustment(self):
        self.assertEqual(holm_adjust([.03,.01,.04]),[.06,.03,.06])

    def test_incomplete_pairs_are_rejected(self):
        rows=self._rows()
        rows=[r for r in rows if not (r["query_id"]=="0-0" and r["method"]=="BACAG")]
        with self.assertRaisesRegex(ValueError,"incomplete paired design"):
            compare(rows,"base","BACAG",bootstrap=100,permutations=100)

    def test_cluster_mismatch_is_rejected(self):
        rows=self._rows()
        rows[1]["cluster_id"]="wrong-brand"
        with self.assertRaisesRegex(ValueError,"cluster_id mismatch"):
            compare(rows,"base","BACAG",bootstrap=100,permutations=100)

    def test_metric_specific_directions_allow_mixed_metrics(self):
        rows=[]
        for c in range(3):
            for method,recall,cer in (("base",.5,.3),("BACAG",.7,.1)):
                rows.extend([
                  {"query_id":str(c),"cluster_id":str(c),"method":method,"metric":"recall","value":recall},
                  {"query_id":str(c),"cluster_id":str(c),"method":method,"metric":"cer","value":cer}])
        result=compare(rows,"base","BACAG",bootstrap=200,permutations=200,
                       metric_directions={"cer":"lower"})
        values={x["metric"]:x for x in result["comparisons"]}
        self.assertAlmostEqual(values["recall"]["mean_paired_improvement"],.2)
        self.assertAlmostEqual(values["cer"]["mean_paired_improvement"],.2)
        self.assertEqual(values["cer"]["direction"],"lower")

    def test_small_cluster_count_reports_inference_resolution_warning(self):
        result=compare(self._rows(),"base","BACAG",bootstrap=200,permutations=200)
        item=result["comparisons"][0]
        self.assertAlmostEqual(item["minimum_attainable_two_sided_p"],.125)
        self.assertFalse(item["can_resolve_alpha_0_05"])
        self.assertTrue(any("Too few independent clusters" in x for x in item["warnings"]))

if __name__=="__main__": unittest.main()
