import json,subprocess,sys,tempfile,unittest
from pathlib import Path
from scripts.evaluate_layout_constraints import evaluate_record

class LayoutConstraintTests(unittest.TestCase):
    def test_overlap_safe_margin_missing_and_overflow_metrics(self):
        row={"regions":{"product":[.01,.2,.6,.8],"headline":[.3,.1,.7,.35]},
             "required_regions":["product","headline","logo"],
             "text_overflow":{"headline":True},"required_text_fields":["headline","body_copy"]}
        m=evaluate_record(row,safe_margin=.03,max_overlap=.01)
        self.assertEqual(m["missing_regions"],["logo"])
        self.assertGreater(m["product_text_overlap_rate"],0)
        self.assertGreater(m["safe_margin_violation_rate"],0)
        self.assertEqual(m["text_overflow_rate"],.5)
    def test_clean_layout_has_zero_violations(self):
        row={"regions":{"product":[.55,.2,.95,.9],"headline":[.05,.1,.4,.25]},
             "required_regions":["product","headline"],"required_text_fields":["headline"],
             "text_overflow":{"headline":False}}
        m=evaluate_record(row,safe_margin=.02)
        self.assertEqual(m["layout_constraint_violation_rate"],0)
    def test_cli_emits_paired_metric_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            row={"query_id":"q1","cluster_id":"brand1","method":"BACAG",
              "regions":{"product":[.55,.2,.95,.9],"headline":[.05,.1,.4,.25]},
              "required_regions":["product","headline"],"required_text_fields":["headline"],
              "text_overflow":{"headline":False}}
            inp=root/"pred.jsonl"; inp.write_text(json.dumps(row)+"\n")
            out=root/"metrics.jsonl"; summary=root/"summary.json"
            p=subprocess.run([sys.executable,"scripts/evaluate_layout_constraints.py",
              "--predictions",str(inp),"--output-jsonl",str(out),"--summary",str(summary)],
              capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            metrics=[json.loads(x)["metric"] for x in out.read_text().splitlines()]
            self.assertIn("product_text_overlap_rate",metrics)

if __name__=="__main__": unittest.main()
