#!/usr/bin/env python3
"""Fail-closed preflight for confirmatory BACAG runs.

Accepts a CSV or JSONL manifest. Synthetic procedural data (license_status
fictional_generated, annotation_status generator_ground_truth) is rejected
unless --allow-generator-labels is passed, which is intended only for
pipeline and gate tests, never for paper results.
"""
import argparse,csv,json,sys
from pathlib import Path

REQUIRED={"image_path","brand_id","product_id","split_group","source_dataset","license_status","annotation_status"}
CLEARED_LICENSE={"verified","permission_granted","public_domain"}
GENERATOR_LICENSE="fictional_generated"
CLEARED_ANNOTATION={"double_annotated","adjudicated"}
GENERATOR_ANNOTATION="generator_ground_truth"

def load_rows(path):
    p=Path(path)
    if p.suffix.lower()==".jsonl":
        with open(p,encoding="utf-8") as f:
            rows=[json.loads(line) for line in f if line.strip()]
        fields=set().union(*(r.keys() for r in rows)) if rows else set()
        return fields,rows
    with open(p,newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        return set(reader.fieldnames or []),list(reader)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--image-root",required=True)
    ap.add_argument("--require-annotations",action="store_true")
    ap.add_argument("--allow-generator-labels",action="store_true",
                    help="Accept synthetic generator data. For pipeline tests only, never paper results.")
    args=ap.parse_args()
    root=Path(args.image_root); issues=[]
    fields,rows=load_rows(args.manifest)
    missing=REQUIRED-fields
    if missing: issues.append("missing columns: "+", ".join(sorted(missing)))
    seen=set(); products={}; generator_rows=0
    for i,r in enumerate(rows,2):
        for k in ("image_path","brand_id","product_id","split_group","source_dataset","license_status"):
            if not str(r.get(k,"") or "").strip(): issues.append(f"row {i}: blank {k}")
        p=(root/str(r.get("image_path",""))).resolve()
        if not p.is_file(): issues.append(f"row {i}: missing image {r.get('image_path')}")
        lic=r.get("license_status")
        if lic==GENERATOR_LICENSE and args.allow_generator_labels:
            generator_rows+=1
        elif lic not in CLEARED_LICENSE:
            issues.append(f"row {i}: license not cleared ({lic})")
        key=str(r.get("image_path",""))
        if key in seen: issues.append(f"row {i}: duplicate image_path {key}")
        seen.add(key)
        if r.get("product_id"): products.setdefault(r["product_id"],set()).add(r.get("split_group",""))
        ann=r.get("annotation_status")
        if args.require_annotations and ann not in CLEARED_ANNOTATION:
            if not (ann==GENERATOR_ANNOTATION and args.allow_generator_labels):
                issues.append(f"row {i}: annotation not independently verified")
    for pid,groups in products.items():
        if len(groups)>1: issues.append(f"product_id {pid} assigned to multiple split_group values")
    report={"manifest":args.manifest,"rows":len(rows),"ready":not issues,"issues":issues,
            "generator_rows_accepted":generator_rows,
            "note":"Preflight checks metadata completeness only; it does not verify legal rights or semantic correctness."}
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if not issues and rows else 2)
if __name__=="__main__": main()
