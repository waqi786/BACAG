import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from PIL import Image

class PrototypeCliTests(unittest.TestCase):
    def test_composition_cli_writes_image_report_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            Image.new("RGB",(240,160),"white").save(root/"background.png")
            Image.new("RGBA",(50,70),(255,0,0,255)).save(root/"product.png")
            project={"schema_version":"1.0","background":"background.png","product_asset":"product.png",
              "layout":{"product":{"x":.55,"y":.2,"width":.4,"height":.7},
                        "headline":{"x":.05,"y":.1,"width":.4,"height":.2}},
              "copy_fields":{"headline":"A new product"},"safe_margin":.01,"max_overlap":.05}
            (root/"project.json").write_text(json.dumps(project),encoding="utf-8")
            proc=subprocess.run([sys.executable,"scripts/run_compositor.py","--project",str(root/"project.json")],
              capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            report=json.loads((root/"outputs/composition_report.json").read_text())
            self.assertTrue(report["provenance"]["output_sha256"])
            self.assertTrue((root/"outputs/creative.png").is_file())

if __name__=="__main__": unittest.main()
