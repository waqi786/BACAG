import json, tempfile, unittest
from pathlib import Path
from scripts.audit_annotation_agreement import compare, load


class AnnotationAgreementTests(unittest.TestCase):
    def test_perfect_box_and_text_agreement(self):
        region={"class":"headline","bbox_xyxy_norm":[0.1,0.1,0.8,0.3],"text":"Fresh today"}
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/"a.jsonl"; b=Path(tmp)/"b.jsonl"
            row={"image_id":"img1","regions":[region]}
            a.write_text(json.dumps(row)+"\n"); b.write_text(json.dumps(row)+"\n")
            report=compare(load(a),load(b))
            self.assertEqual(report["overall_mean_matched_iou"],1.0)
            self.assertEqual(report["classes"]["headline"]["text_exact_match"],1.0)

    def test_unmatched_regions_are_reported(self):
        a={"img1","logo"}
        left={("img1","logo"):[{"bbox_xyxy_norm":[0,0,.2,.2],"text":None}]}
        right={("img1","logo"):[]}
        report=compare(left,right)
        self.assertEqual(report["classes"]["logo"]["unmatched_a"],1)
        self.assertEqual(report["classes"]["logo"]["unmatched_b"],0)


if __name__=="__main__": unittest.main()
