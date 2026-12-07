import csv,json,subprocess,sys,tempfile,unittest
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_boxes import iou,center_error,validate_box

class ResearchPipelineTests(unittest.TestCase):
    def test_box_metrics(self):
        self.assertAlmostEqual(iou([0,0,1,1],[0,0,1,1]),1.0)
        self.assertAlmostEqual(iou([0,0,.5,.5],[.5,.5,1,1]),0.0)
        self.assertAlmostEqual(center_error([0,0,1,1],[0,0,1,1]),0.0)
    def test_invalid_box_rejected(self):
        with self.assertRaises(ValueError): validate_box([0,0,2,1],"box")
    def test_fewshot_fails_on_blank_product_id(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); src=td/"in.csv"; out=td/"out.json"
            with src.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=["image_path","brand_id","product_id"]);w.writeheader()
                w.writerow({"image_path":"a.png","brand_id":"A","product_id":""})
            p=subprocess.run([sys.executable,str(ROOT/"scripts/build_fewshot_manifest.py"),"--input",str(src),"--output",str(out)],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn("Blank product_id",p.stdout+p.stderr)
    def test_grouped_split_prevents_product_group_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); src=td/"in.csv"; out=td/"split.json"
            rows=[]
            for brand in ["A","B"]:
                for i in range(10):
                    rows.append({"image_path":f"{brand}/{i}.png","brand_id":brand,"product_id":f"{brand}-p{i}","split_group":f"{brand}-g{i}"})
            with src.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            p=subprocess.run([sys.executable,str(ROOT/"scripts/build_grouped_splits.py"),"--input",str(src),"--output",str(out),"--protocol","seen_brand_grouped"],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            data=json.loads(out.read_text()); owners={}
            for split,items in data["splits"].items():
                for r in items:
                    key=(r["brand_id"],r["split_group"])
                    self.assertNotIn(key,owners); owners[key]=split
    def test_annotation_validation_checks_normalized_boxes(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); (td/"im.png").parent.mkdir(exist_ok=True); Image.new("RGB",(20,10)).save(td/"im.png")
            ann={"schema_version":"1.0","image_id":"x","image_path":"im.png","image_width":20,"image_height":10,"annotator_id":"a","verification":"single_annotator","complete_classes":["product"],"regions":[{"region_id":"r1","class":"product","bbox_xyxy_norm":[0.1,0.1,0.8,0.8],"text":None,"verification":"single_annotator"}]}
            af=td/"ann.jsonl";af.write_text(json.dumps(ann)+"\n"); report=td/"report.json"
            p=subprocess.run([sys.executable,str(ROOT/"scripts/validate_annotations.py"),"--annotations",str(af),"--dataset-root",str(td),"--report",str(report)],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            self.assertTrue(json.loads(report.read_text())["valid"])

    def test_annotation_validator_rejects_region_outside_reviewed_classes(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); Image.new("RGB",(20,10)).save(td/"im.png")
            ann={"schema_version":"1.0","image_id":"x","image_path":"im.png","image_width":20,"image_height":10,"annotator_id":"a","verification":"single_annotator","complete_classes":["logo"],"regions":[{"region_id":"r1","class":"product","bbox_xyxy_norm":[0.1,0.1,0.8,0.8],"text":None,"verification":"single_annotator"}]}
            af=td/"ann.jsonl"; af.write_text(json.dumps(ann)+"\n"); report=td/"report.json"
            p=subprocess.run([sys.executable,str(ROOT/"scripts/validate_annotations.py"),"--annotations",str(af),"--dataset-root",str(td),"--report",str(report)],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn("region_class_not_marked_complete",json.dumps(json.loads(report.read_text())["errors"]))

if __name__=="__main__": unittest.main()
