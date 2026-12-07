#!/usr/bin/env python3
"""Audit BACAG's curated image manifest for identity and split leakage.

CSV columns: image_path, brand_id, product_id, split, split_group.
Supported splits: train, validation, test, heldout_brand, support.
The 'support' split is reserved for explicitly supplied few-shot references to
held-out brands; it must never be included in gradient-based training.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path

ALLOWED={"train","validation","test","heldout_brand","support"}
BASE={"train","validation","test"}

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--image-root",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    root=Path(args.image_root)
    with open(args.manifest,newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        required={"image_path","brand_id","product_id","split","split_group"}
        missing=required-set(reader.fieldnames or [])
        if missing: raise SystemExit(f"Missing columns: {sorted(missing)}")
        rows=list(reader)
    if not rows: raise SystemExit("Manifest is empty")
    by_brand=defaultdict(set); by_group=defaultdict(set); by_product=defaultdict(set)
    hashes=defaultdict(list); image_sha256={}; errors=[]; missing_images=[]
    for line,row in enumerate(rows,start=2):
        vals={k:(row.get(k) or "").strip() for k in required}
        if not all(vals.values()):
            errors.append(f"line {line}: blank required field"); continue
        if vals["split"] not in ALLOWED:
            errors.append(f"line {line}: invalid split {vals['split']}"); continue
        by_brand[vals["brand_id"]].add(vals["split"])
        by_group[(vals["brand_id"],vals["split_group"])].add(vals["split"])
        by_product[(vals["brand_id"],vals["product_id"])].add(vals["split"])
        p=root/vals["image_path"]
        if not p.is_file():
            missing_images.append(vals["image_path"]); continue
        digest=sha256(p)
        image_sha256[vals["image_path"]]=digest
        hashes[digest].append({"image_path":vals["image_path"],"split":vals["split"],"brand_id":vals["brand_id"]})
    # Exact duplicate files may never cross any evaluation boundary.
    duplicate_hashes=[]
    for digest,items in hashes.items():
        if len(items)>1:
            duplicate_hashes.append({"sha256":digest,"items":items})
            if len({x["split"] for x in items})>1:
                errors.append("exact duplicate image crosses splits: "+", ".join(x["image_path"] for x in items))
    for (brand,group),splits in by_group.items():
        if len(splits)>1: errors.append(f"split_group leakage for brand={brand}, group={group}: {sorted(splits)}")
    for brand,splits in by_brand.items():
        if "heldout_brand" in splits and (splits & BASE):
            errors.append(f"held-out brand {brand} also occurs in base splits {sorted(splits & BASE)}")
        if "support" in splits and "heldout_brand" not in splits:
            errors.append(f"support split brand {brand} has no heldout_brand query records")
    # Same product appearing in train and test is allowed only as a declared
    # reference-conditioned task; it must be reported, never hidden.
    product_overlap=[]
    for (brand,product),splits in by_product.items():
        if "train" in splits and ({"validation","test","heldout_brand"} & splits):
            product_overlap.append({"brand_id":brand,"product_id":product,"splits":sorted(splits)})
    report={
        "n_records":len(rows),"n_brands":len(by_brand),"n_missing_images":len(missing_images),
        "n_exact_duplicate_groups":len(duplicate_hashes),"n_errors":len(errors),
        "missing_images":missing_images,"image_sha256":image_sha256,"exact_duplicate_groups":duplicate_hashes,
        "same_product_across_train_eval":product_overlap,
        "policy_notes":[
            "heldout_brand identities cannot occur in gradient-training/validation/test base splits",
            "support records are few-shot conditioning only and must never enter gradient training",
            "same-product train/evaluation overlap is disclosed because product-reference conditioning may intentionally require it; report this separately from product-disjoint few-shot results"
        ],
        "errors":errors
    }
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    if errors or missing_images: raise SystemExit(2)
if __name__=="__main__": main()
