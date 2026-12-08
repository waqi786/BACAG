import tempfile,unittest,json,subprocess,sys
from pathlib import Path
from PIL import Image
from scripts.extract_generated_region_crops import crop_box

class GeneratedCropTests(unittest.TestCase):
    def test_crop_uses_normalized_region(self):
        image=Image.new("RGB",(100,80),"white")
        self.assertEqual(crop_box(image,[.2,.25,.6,.75],0).size,(40,40))
    def test_invalid_box_rejected(self):
        with self.assertRaises(ValueError): crop_box(Image.new("RGB",(20,20)),[.8,.2,.2,.8])
    def test_cli_extracts_product_and_logo_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); Image.new("RGB",(100,80),"white").save(root/"generated.png")
            rows=[{"query_id":"q1","cluster_id":"b1","method":"BACAG","image_path":"generated.png",
              "product_box_xyxy":[.5,.2,.9,.8],"logo_box_xyxy":[.05,.05,.2,.2],"box_source":"predicted"}]
            (root/"pred.jsonl").write_text(json.dumps(rows[0])+"\n")
            proc=subprocess.run([sys.executable,"scripts/extract_generated_region_crops.py",
              "--predictions",str(root/"pred.jsonl"),"--image-root",str(root),
              "--output-dir",str(root/"crops"),"--output-jsonl",str(root/"crops.jsonl")],
              capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(len(list((root/"crops").glob("*.png"))),2)

    def test_failed_generation_is_preserved_without_dropping_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            row={"query_id":"qfail","cluster_id":"brand1","method":"BACAG",
                 "generation_status":"failed","box_source":"predicted"}
            (root/"pred.jsonl").write_text(json.dumps(row)+"\n")
            proc=subprocess.run([sys.executable,"scripts/extract_generated_region_crops.py",
              "--predictions",str(root/"pred.jsonl"),"--image-root",str(root),
              "--output-dir",str(root/"crops"),"--output-jsonl",str(root/"crops.jsonl")],
              capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            record=json.loads((root/"crops.jsonl").read_text())
            self.assertEqual(record["generation_status"],"failed")
            self.assertIsNone(record["product_crop"])
            self.assertIsNone(record["brand_crop"])

if __name__=="__main__": unittest.main()
