#!/usr/bin/env python3
"""Run BACAG's deterministic composition stage from a portable JSON project."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from PIL import Image
from bacag.compositor import compose_creative, save_composition_report
from bacag.evaluation import layout_constraint_violations

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def resolve(base: Path, value):
    if value is None: return None
    path=(base/str(value)).resolve()
    if not path.is_file(): raise FileNotFoundError(f"project asset does not exist: {path}")
    return path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",required=True,help="JSON campaign project manifest")
    parser.add_argument("--output-dir",default=None)
    parser.add_argument("--strict",action="store_true",help="Exit non-zero for any validation warning")
    args=parser.parse_args()
    project_path=Path(args.project).resolve()
    project=json.loads(project_path.read_text(encoding="utf-8"))
    base=project_path.parent
    if project.get("schema_version")!="1.0":
        raise SystemExit("project schema_version must be '1.0'")
    background_path=resolve(base,project.get("background"))
    if background_path is None: raise SystemExit("project must define background")
    product_path=resolve(base,project.get("product_asset"))
    logo_path=resolve(base,project.get("logo_asset"))
    font_path=resolve(base,project.get("font"))
    output_dir=Path(args.output_dir).resolve() if args.output_dir else (base/project.get("output_dir","outputs")).resolve()
    output_dir.mkdir(parents=True,exist_ok=True)
    output_image=output_dir/"creative.png"
    output_report=output_dir/"composition_report.json"
    with Image.open(background_path) as im: background=im.convert("RGB")
    with Image.open(product_path) as im: product=im.convert("RGBA") if product_path else None
    # Avoid opening an optional asset when absent.
    logo=None
    if logo_path:
        with Image.open(logo_path) as im: logo=im.convert("RGBA")
    if product_path:
        with Image.open(product_path) as im: product=im.convert("RGBA")
    image,report=compose_creative(
        background,project.get("layout",{}),project.get("copy_fields",{}),
        product_asset=product,logo_asset=logo,font_path=font_path,
        max_font_size=int(project.get("max_font_size",64)),
        min_font_size=int(project.get("min_font_size",10)),
        output_path=output_image)
    xyxy={}
    for name,region in report["layout_regions"].items():
        x,y,w,h=region["x"],region["y"],region["width"],region["height"]
        xyxy[name]=[x,y,x+w,y+h]
    validation=layout_constraint_violations(
        xyxy,safe_margin=float(project.get("safe_margin",0.02)),
        max_overlap=float(project.get("max_overlap",0.05)))
    report["validation"]={
        "layout_violations":validation,
        "text_overflow_fields":[k for k,v in report["text_overflow"].items() if v],
        "warnings":list(report["warnings"]),
        "passed":not validation and not any(report["text_overflow"].values()) and not report["warnings"]
    }
    report["provenance"]={
        "project_file":str(project_path),
        "project_sha256":sha256(project_path),
        "input_sha256":{"background":sha256(background_path),
          **({"product":sha256(product_path)} if product_path else {}),
          **({"logo":sha256(logo_path)} if logo_path else {})},
        "output_sha256":sha256(output_image),
        "font":str(font_path) if font_path else None
    }
    save_composition_report(report,output_report)
    print(json.dumps({"image":str(output_image),"report":str(output_report),
                      "validation":report["validation"],"provenance":report["provenance"]},indent=2))
    if args.strict and not report["validation"]["passed"]: raise SystemExit(2)

if __name__=="__main__": main()
