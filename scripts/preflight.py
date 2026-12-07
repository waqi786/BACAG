#!/usr/bin/env python3
"""Fail-closed preflight for confirmatory BACAG runs."""
import argparse,csv,json,sys
from pathlib import Path

REQUIRED={"image_path","brand_id","product_id","split_group","source_dataset","license_status","annotation_status"}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--image-root",required=True)
    ap.add_argument("--require-annotations",action="store_true")
    args=ap.parse_args()
    root=Path(args.image_root); issues=[]; rows=[]
    with open(args.manifest,newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f); missing=REQUIRED-set(reader.fieldnames or [])
        if missing: issues.append("missing columns: "+", ".join(sorted(missing)))
        rows=list(reader)
    seen=set(); products={}
    for i,r in enumerate(rows,2):
        for k in ("image_path","brand_id","product_id","split_group","source_dataset","license_status"):
            if not r.get(k,"").strip(): issues.append(f"row {i}: blank {k}")
        p=(root/r.get("image_path","")).resolve()
        if not p.is_file(): issues.append(f"row {i}: missing image {r.get('image_path')}")
        if r.get("license_status") not in {"verified","permission_granted","public_domain"}:
            issues.append(f"row {i}: license not cleared ({r.get('license_status')})")
        key=r.get("image_path","")
        if key in seen: issues.append(f"row {i}: duplicate image_path {key}")
        seen.add(key)
        if r.get("product_id"): products.setdefault(r["product_id"],set()).add(r.get("split_group",""))
        if args.require_annotations and r.get("annotation_status") not in {"double_annotated","adjudicated"}:
            issues.append(f"row {i}: annotation not independently verified")
    for pid,groups in products.items():
        if len(groups)>1: issues.append(f"product_id {pid} assigned to multiple split_group values")
    report={"manifest":args.manifest,"rows":len(rows),"ready":not issues,"issues":issues,
            "note":"Preflight checks metadata completeness only; it does not verify legal rights or semantic correctness."}
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if not issues and rows else 2)
if __name__=="__main__": main()
