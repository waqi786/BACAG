#!/usr/bin/env python3
"""Extract product/logo regions from generated outputs for frozen retrieval evaluation."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from PIL import Image

def crop_box(image,box,padding=0.05):
    if not isinstance(box,list) or len(box)!=4:
        raise ValueError("region box must be normalized xyxy")
    x1,y1,x2,y2=map(float,box)
    if not (0<=x1<x2<=1 and 0<=y1<y2<=1):
        raise ValueError(f"invalid normalized xyxy region: {box}")
    width,height=image.size
    dx=(x2-x1)*padding; dy=(y2-y1)*padding
    left=max(0,int((x1-dx)*width)); top=max(0,int((y1-dy)*height))
    right=min(width,int((x2+dx)*width+0.9999)); bottom=min(height,int((y2+dy)*height+0.9999))
    if right<=left or bottom<=top: raise ValueError("region crop has zero area")
    return image.crop((left,top,right,bottom))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions",required=True,help="JSONL with image_path and predicted product/logo boxes")
    ap.add_argument("--image-root",required=True)
    ap.add_argument("--output-dir",required=True)
    ap.add_argument("--output-jsonl",required=True)
    ap.add_argument("--padding",type=float,default=.05)
    args=ap.parse_args()
    if not 0<=args.padding<=.5: raise SystemExit("padding must be in [0,0.5]")
    root=Path(args.image_root).resolve(); out=Path(args.output_dir).resolve()
    if not out.is_relative_to(root):
        raise SystemExit("output-dir must be inside image-root so the crop manifest can be consumed safely")
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; seen=set()
    for line_no,line in enumerate(Path(args.predictions).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        for key in ("query_id","cluster_id","method","box_source"):
            if key not in row: raise ValueError(f"line {line_no}: missing {key}")
        if row.get("generation_status","success")=="success" and not row.get("image_path"):
            raise ValueError(f"line {line_no}: successful generation requires image_path")
        if row.get("generation_status","success") not in {"success","failed"}:
            raise ValueError(f"line {line_no}: generation_status must be success or failed")
        if row["box_source"] not in {"predicted","oracle"}:
            raise ValueError(f"line {line_no}: box_source must be predicted or oracle")
        key=(str(row["query_id"]),str(row["method"]))
        if key in seen: raise ValueError(f"line {line_no}: duplicate query/method {key}")
        seen.add(key)
        token=hashlib.sha256((key[0]+"|"+key[1]).encode()).hexdigest()[:16]
        crop_paths={"product":None,"logo":None}
        generation_status=row.get("generation_status","success")
        if generation_status=="success":
            image_path=(root/row["image_path"]).resolve()
            if not image_path.is_relative_to(root) or not image_path.is_file():
                raise FileNotFoundError(f"unsafe or missing generated image: {row['image_path']}")
            with Image.open(image_path) as source:
                image=source.convert("RGB")
                for role,field in (("product","product_box_xyxy"),("logo","logo_box_xyxy")):
                    box=row.get(field)
                    if box is None: continue
                    crop=crop_box(image,box,args.padding)
                    crop.save(out/f"{token}_{role}.png")
                    crop_paths[role]=str((out/f"{token}_{role}.png").relative_to(root))
        rows.append({"query_id":key[0],"cluster_id":str(row["cluster_id"]),"method":key[1],
          "product_crop":crop_paths["product"],"brand_crop":crop_paths["logo"],
          "generation_status":generation_status,
          "box_source":row["box_source"],"padding_fraction":args.padding})
    if not rows: raise SystemExit("No crop records created")
    destination=Path(args.output_jsonl); destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf-8")
    print(json.dumps({"records":len(rows),"box_sources":sorted({r["box_source"] for r in rows}),
      "output_dir":str(out),"manifest":str(destination),
      "warning":"Oracle-box crops are diagnostics only; primary results should use predicted boxes."},indent=2))

if __name__=="__main__": main()
