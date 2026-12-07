#!/usr/bin/env python3
"""Validate BACAG JSONL semantic annotations and image/box consistency."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from PIL import Image

CLASSES={"product","logo","headline","body_copy","price","call_to_action","background","other"}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--annotations",required=True,help="JSONL, one image annotation per line")
    ap.add_argument("--dataset-root",required=True)
    ap.add_argument("--report",required=True)
    args=ap.parse_args()
    root=Path(args.dataset_root); errors=[]; seen=set(); n_images=0; n_regions=0
    for line_no,line in enumerate(Path(args.annotations).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        try: item=json.loads(line)
        except Exception as e:
            errors.append({"line":line_no,"error":f"invalid_json:{e}"}); continue
        n_images+=1
        required=["schema_version","image_id","image_path","image_width","image_height","annotator_id","regions"]
        for key in required:
            if key not in item: errors.append({"line":line_no,"error":f"missing:{key}"})
        image_id=item.get("image_id")
        if image_id in seen: errors.append({"line":line_no,"error":f"duplicate_image_id:{image_id}"})
        seen.add(image_id)
        path=root/item.get("image_path","")
        try:
            with Image.open(path) as im: size=im.size
            if list(size)!=[item.get("image_width"),item.get("image_height")]:
                errors.append({"line":line_no,"error":f"dimension_mismatch:{size}"})
        except Exception as e: errors.append({"line":line_no,"error":f"image_unreadable:{e}"})
        for ri,r in enumerate(item.get("regions",[])):
            n_regions+=1
            box=r.get("bbox_xyxy_norm")
            if r.get("class") not in CLASSES: errors.append({"line":line_no,"region":ri,"error":"invalid_class"})
            if not isinstance(box,list) or len(box)!=4 or any(not isinstance(v,(int,float)) for v in box):
                errors.append({"line":line_no,"region":ri,"error":"bbox_must_be_four_numbers"}); continue
            x1,y1,x2,y2=box
            if not (0<=x1<x2<=1 and 0<=y1<y2<=1):
                errors.append({"line":line_no,"region":ri,"error":f"invalid_normalized_xyxy:{box}"})
    report={"images":n_images,"regions":n_regions,"errors":errors,"valid":len(errors)==0}
    out=Path(args.report); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="errors"}|{"n_errors":len(errors),"report":str(out)},indent=2))
    if errors: raise SystemExit(1)
if __name__=="__main__": main()
