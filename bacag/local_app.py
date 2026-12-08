"""Minimal local browser UI for BACAG deterministic composition (stdlib only)."""
from __future__ import annotations
import argparse, hashlib, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote
from PIL import Image
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from bacag.compositor import compose_creative, save_composition_report
from bacag.evaluation import layout_constraint_violations

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BACAG Local Creative Studio</title>
<style>
body{font:15px system-ui;margin:0;background:#f4f5f7;color:#18202a}header{background:#172334;color:white;padding:18px 24px}
main{max-width:1100px;margin:22px auto;padding:0 16px;display:grid;grid-template-columns:minmax(300px,1fr) minmax(300px,1fr);gap:18px}
section{background:white;border:1px solid #d9dee6;border-radius:12px;padding:18px}
label{display:block;font-weight:600;margin:12px 0 5px}input,textarea{box-sizing:border-box;width:100%;padding:9px;border:1px solid #bcc5d1;border-radius:7px;font:13px ui-monospace,monospace}
textarea{min-height:180px}button{margin-top:14px;padding:11px 16px;border:0;border-radius:8px;background:#1e5bb8;color:white;font-weight:700;cursor:pointer}
img{max-width:100%;border:1px solid #d9dee6;border-radius:8px;background:#eee}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:10px;border-radius:8px}
small{color:#586577}.wide{grid-column:1/-1}@media(max-width:760px){main{grid-template-columns:1fr}}
</style></head><body>
<header><b>BACAG · Local Creative Studio</b><div><small style="color:#d7e2ef">Local-only composition prototype · no cloud upload</small></div></header>
<main>
<section><h2>Campaign inputs</h2>
<label>Background image path (relative to repository root)</label><input id="background" value="assets/background.png">
<label>Product cutout path (optional)</label><input id="product" value="assets/product.png">
<label>Approved logo path (optional)</label><input id="logo" value="assets/logo.png">
<label>Font path (optional)</label><input id="font" value="">
<label>Layout regions · normalized x/y/width/height</label>
<textarea id="layout">{
  "logo":{"x":0.04,"y":0.04,"width":0.16,"height":0.12},
  "headline":{"x":0.05,"y":0.20,"width":0.42,"height":0.22},
  "body_copy":{"x":0.05,"y":0.46,"width":0.40,"height":0.16},
  "price":{"x":0.05,"y":0.67,"width":0.22,"height":0.10},
  "call_to_action":{"x":0.05,"y":0.82,"width":0.35,"height":0.12},
  "product":{"x":0.52,"y":0.16,"width":0.43,"height":0.78}
}</textarea>
<label>Exact copy fields</label>
<textarea id="copy">{
  "headline":"Your campaign headline",
  "body_copy":"Your approved supporting copy.",
  "price":"$49.00",
  "call_to_action":"Shop now"
}</textarea>
<button id="generate">Compose creative</button>
<p><small>Put your own licensed assets in the repository's assets/ folder. Regions are normalized from 0 to 1. The server binds to localhost by default.</small></p>
</section>
<section><h2>Preview and validation</h2><div id="status">No composition generated yet.</div>
<p><img id="preview" alt="Generated advertisement preview" hidden></p>
<pre id="report">Composition report will appear here.</pre>
</section>
<section class="wide"><h3>Research boundary</h3><p>This UI places the supplied product/logo and renders exact copy over an existing background. It does not run the diffusion model, infer brand identity, segment products, or prove OCR readability. A green validation status means only that configured geometric and text-fit checks passed.</p></section>
</main>
<script>
const $=id=>document.getElementById(id);
$("generate").onclick=async()=>{
  $("status").textContent="Composing…";
  try{
    const payload={background:$("background").value.trim(),product_asset:$("product").value.trim()||null,
      logo_asset:$("logo").value.trim()||null,font:$("font").value.trim()||null,
      layout:JSON.parse($("layout").value),copy_fields:JSON.parse($("copy").value)};
    const res=await fetch("/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const data=await res.json();
    if(!res.ok) throw new Error(data.error||"Composition failed");
    $("preview").src="/output/creative.png?v="+Date.now(); $("preview").hidden=false;
    $("report").textContent=JSON.stringify(data,null,2);
    $("status").textContent=data.validation.passed?"Validation checks passed":"Validation warnings found — inspect report";
  }catch(e){$("status").textContent="Error";$("report").textContent=String(e);}
};
</script></body></html>"""

def digest(path: Path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def create_handler(root: Path):
    root=root.resolve()
    out_dir=root/"outputs"/"local_app"
    out_dir.mkdir(parents=True,exist_ok=True)
    class Handler(BaseHTTPRequestHandler):
        def _json(self,status,payload):
            body=json.dumps(payload,ensure_ascii=False).encode()
            self.send_response(status); self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path=="/":
                body=PAGE.encode(); self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
                self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body); return
            route=self.path.split("?")[0]
            if route in {"/output/creative.png","/output/report.json"}:
                path=out_dir/("creative.png" if route.endswith(".png") else "composition_report.json")
                if not path.is_file(): self._json(404,{"error":"Generate a creative first"}); return
                body=path.read_bytes(); self.send_response(200)
                self.send_header("Content-Type","image/png" if route.endswith(".png") else "application/json")
                self.send_header("Cache-Control","no-store"); self.send_header("Content-Length",str(len(body)))
                self.end_headers(); self.wfile.write(body); return
            self._json(404,{"error":"Not found"})
        def do_POST(self):
            if self.path!="/generate": self._json(404,{"error":"Not found"}); return
            if int(self.headers.get("Content-Length","0"))>1_000_000:
                self._json(413,{"error":"Request too large"}); return
            try:
                data=json.loads(self.rfile.read(int(self.headers.get("Content-Length","0"))))
                def asset(value,required=False):
                    if not value:
                        if required: raise ValueError("background path is required")
                        return None
                    path=(root/str(value)).resolve()
                    if not path.is_relative_to(root): raise ValueError("asset path must remain inside repository root")
                    if not path.is_file(): raise FileNotFoundError(f"asset not found: {value}")
                    return path
                bg=asset(data.get("background"),True); product=asset(data.get("product_asset"))
                logo=asset(data.get("logo_asset")); font=asset(data.get("font"))
                if not isinstance(data.get("layout"),dict) or not isinstance(data.get("copy_fields"),dict):
                    raise ValueError("layout and copy_fields must be JSON objects")
                with Image.open(bg) as im: background=im.convert("RGB")
                product_img=None
                if product:
                    with Image.open(product) as im: product_img=im.convert("RGBA")
                logo_img=None
                if logo:
                    with Image.open(logo) as im: logo_img=im.convert("RGBA")
                image,report=compose_creative(background,data["layout"],data["copy_fields"],
                    product_asset=product_img,logo_asset=logo_img,font_path=font,output_path=out_dir/"creative.png")
                boxes={}
                for name,r in report["layout_regions"].items():
                    boxes[name]=[r["x"],r["y"],r["x"]+r["width"],r["y"]+r["height"]]
                violations=layout_constraint_violations(boxes,
                    safe_margin=float(data.get("safe_margin",.02)),
                    max_overlap=float(data.get("max_overlap",.05)))
                report["validation"]={"layout_violations":violations,
                    "text_overflow_fields":[k for k,v in report["text_overflow"].items() if v],
                    "warnings":report["warnings"],
                    "passed":not violations and not any(report["text_overflow"].values()) and not report["warnings"]}
                report["provenance"]={"input_sha256":{"background":digest(bg),
                    **({"product":digest(product)} if product else {}),
                    **({"logo":digest(logo)} if logo else {})},
                    "output_sha256":digest(out_dir/"creative.png")}
                save_composition_report(report,out_dir/"composition_report.json")
                self._json(200,{"validation":report["validation"],"provenance":report["provenance"],
                    "report_url":"/output/report.json","image_url":"/output/creative.png"})
            except Exception as exc:
                self._json(400,{"error":str(exc)})
        def log_message(self,fmt,*args): pass
    return Handler

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",default=".")
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8765)
    args=parser.parse_args()
    root=Path(args.root).resolve()
    if args.host not in {"127.0.0.1","localhost","::1"}:
        print("Warning: non-loopback host exposes local file paths and generated assets to your network.")
    server=ThreadingHTTPServer((args.host,args.port),create_handler(root))
    print(f"BACAG Local Creative Studio: http://{args.host}:{args.port} (root={root})")
    try: server.serve_forever()
    except KeyboardInterrupt: print("\nStopping BACAG Local Creative Studio.")
    finally: server.server_close()

if __name__=="__main__": main()
