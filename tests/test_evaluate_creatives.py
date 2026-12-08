import json, subprocess, sys, tempfile, unittest
from pathlib import Path

class CreativeEvaluationCliTests(unittest.TestCase):
    def test_emits_paired_long_format_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            records=[
              {"query_id":"q1","cluster_id":"brand1","method":"base",
               "text":{"headline":{"reference":"Shop now","ocr":"Shop new"}},
               "brand":{"ranked_ids":["b1","b2"],"relevant_ids":["b1"]}},
              {"query_id":"q1","cluster_id":"brand1","method":"BACAG",
               "text":{"headline":{"reference":"Shop now","ocr":"Shop now"}},
               "brand":{"ranked_ids":["b1","b2"],"relevant_ids":["b1"]}}]
            inp=root/"predictions.jsonl"
            inp.write_text("".join(json.dumps(x)+"\n" for x in records),encoding="utf-8")
            out=root/"metrics.jsonl"; summary=root/"summary.json"
            proc=subprocess.run([sys.executable,"scripts/evaluate_creatives.py",
              "--predictions",str(inp),"--output-jsonl",str(out),"--summary",str(summary)],
              capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            rows=[json.loads(x) for x in out.read_text().splitlines()]
            self.assertTrue(any(x["metric"]=="headline_text_exact_match" and x["method"]=="BACAG" and x["value"]==1.0 for x in rows))
            self.assertTrue(any(x["metric"]=="brand_recall_at_1" for x in rows))
            self.assertFalse(any(x["metric"].endswith("gallery_size") or x["metric"].endswith("relevant_count") for x in rows))

if __name__=="__main__": unittest.main()
