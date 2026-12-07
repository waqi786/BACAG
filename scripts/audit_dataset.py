#!/usr/bin/env python3
"""Create a provenance-aware image manifest and exclusion/duplicate audit.

Does not infer brand, product identity, licensing, or semantic labels from filenames.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path
from PIL import Image

EXTS={".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"}

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--exclusions",default=None)
    ap.add_argument("--source-dataset",default="unknown")
    ap.add_argument("--license-status",default="unknown")
    args=ap.parse_args()
    root=Path(args.root).resolve()
    if not root.is_dir(): raise SystemExit(f"Dataset root not found: {root}")
    files=sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    hashes=defaultdict(list); rows=[]; exclusions=[]
    for p in files:
        rel=p.relative_to(root).as_posix()
        try:
            digest=sha256(p)
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                width,height=im.size; fmt=im.format
            hashes[digest].append(rel)
            rows.append({
                "image_id":digest[:16],"image_path":rel,"sha256":digest,
                "width":width,"height":height,"format":fmt,
                "source_dataset":args.source_dataset,"source_image_id":"",
                "brand_id":"","product_id":"","duplicate_group":digest,
                "license_status":args.license_status,"annotation_status":"unannotated",
                "split_group":"","notes":"brand_id/product_id intentionally blank; curate from provenance"
            })
        except Exception as e:
            exclusions.append({"image_path":rel,"reason":f"unreadable_image:{type(e).__name__}:{e}"})
    duplicate_groups=[v for v in hashes.values() if len(v)>1]
    duplicate_lookup={x for group in duplicate_groups for x in group}
    for row in rows:
        if row["image_path"] in duplicate_lookup:
            row["notes"]="exact-byte duplicate; assign one canonical record or document retention"
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["image_id","image_path"])
        w.writeheader(); w.writerows(rows)
    exclusion_path=Path(args.exclusions) if args.exclusions else out.with_name("exclusions.json")
    exclusion_path.parent.mkdir(parents=True,exist_ok=True)
    exclusion_path.write_text(json.dumps(exclusions,indent=2),encoding="utf-8")
    report={
        "root":str(root),"discovered_files":len(files),"readable_images":len(rows),
        "excluded_unreadable":len(exclusions),"unique_sha256":len(hashes),
        "exact_duplicate_groups":len(duplicate_groups),
        "exact_duplicate_files_beyond_canonical":sum(len(g)-1 for g in duplicate_groups),
        "warning":"This audit does not establish brand/product identity, license, near-duplicate status, or semantic annotations.",
        "manifest":str(out),"exclusions":str(exclusion_path)
    }
    out.with_suffix(".audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
