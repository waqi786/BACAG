import json, tempfile, unittest
from pathlib import Path
from PIL import Image
from bacag.semantic_layout_data import VerifiedSemanticLayoutDataset, SEMANTIC_CLASSES


class VerifiedSemanticLayoutTests(unittest.TestCase):
    def _write(self, root, verification="adjudicated"):
        Image.new("RGB", (100, 80)).save(root / "ad.png")
        row = {
            "schema_version":"1.0", "image_id":"ad1", "image_path":"ad.png",
            "image_width":100, "image_height":80, "annotator_id":"a+b",
            "verification":verification, "complete_classes":["product","logo","headline"],
            "regions":[
                {"region_id":"r1","class":"product","bbox_xyxy_norm":[0.1,0.2,0.7,0.8],"text":None,"verification":"adjudicated"}
            ]
        }
        p=root/"ann.jsonl"; p.write_text(json.dumps(row)+"\n"); return p

    def test_verified_record_produces_masked_class_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=self._write(root)
            ds=VerifiedSemanticLayoutDataset(p,root)
            image,boxes,mask,presence,presence_mask,image_id=ds[0]
            self.assertEqual(image_id,"ad1")
            self.assertEqual(boxes.shape,(len(SEMANTIC_CLASSES),4))
            self.assertTrue(mask[0]); self.assertEqual(int(mask.sum()),1)
            self.assertAlmostEqual(float(boxes[0,2]),0.6,places=5)
            self.assertTrue(presence_mask[0]); self.assertEqual(float(presence[0]),1.0)
            self.assertTrue(presence_mask[1]); self.assertEqual(float(presence[1]),0.0)
            self.assertFalse(presence_mask[4])

    def test_other_region_is_explicitly_excluded_from_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=self._write(root)
            row=json.loads(p.read_text())
            row["regions"].append({"region_id":"r2","class":"other","bbox_xyxy_norm":[0.2,0.2,0.4,0.4],"text":None,"verification":"adjudicated"})
            p.write_text(json.dumps(row)+"\n")
            ds=VerifiedSemanticLayoutDataset(p,root)
            self.assertEqual(int(ds.rows[0][3].sum()),1)

    def test_duplicate_complete_class_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=self._write(root)
            row=json.loads(p.read_text()); row["complete_classes"]=["logo","logo"]
            p.write_text(json.dumps(row)+"\n")
            with self.assertRaises(ValueError):
                VerifiedSemanticLayoutDataset(p,root)


    def test_unverified_region_is_rejected_even_if_image_record_is_adjudicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=self._write(root)
            row=json.loads(p.read_text())
            row["regions"][0]["verification"]="single_annotator"
            p.write_text(json.dumps(row)+"\n")
            with self.assertRaisesRegex(ValueError, "region annotation is not independently verified"):
                VerifiedSemanticLayoutDataset(p,root)

    def test_single_annotator_is_not_accepted_as_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=self._write(root,"single_annotator")
            with self.assertRaises(ValueError):
                VerifiedSemanticLayoutDataset(p,root)

    def test_duplicate_semantic_class_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=self._write(root)
            row=json.loads(p.read_text())
            row["regions"].append({"region_id":"r2","class":"product","bbox_xyxy_norm":[0.2,0.2,0.5,0.5],"text":None,"verification":"adjudicated"})
            p.write_text(json.dumps(row)+"\n")
            with self.assertRaises(ValueError):
                VerifiedSemanticLayoutDataset(p,root)


if __name__=="__main__": unittest.main()
