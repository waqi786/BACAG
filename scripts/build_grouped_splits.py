#!/usr/bin/env python3
"""Create leakage-aware seen-brand or unseen-brand grouped split manifests."""
import argparse,csv,json,random,hashlib
from collections import defaultdict
from pathlib import Path

REQ={"image_path","brand_id","product_id","split_group"}
def seed_for(seed,key):
    return int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:8],16)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--protocol",choices=["seen_brand_grouped","unseen_brand"],required=True)
    ap.add_argument("--test-fraction",type=float,default=.2)
    ap.add_argument("--val-fraction",type=float,default=.1)
    ap.add_argument("--heldout-brands",default="",help="Comma-separated exact brand IDs for unseen_brand")
    ap.add_argument("--seed",type=int,default=2026)
    args=ap.parse_args()
    if not 0<args.test_fraction<1 or not 0<=args.val_fraction<1:
        raise SystemExit("Fractions out of range")
    with open(args.input,newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        missing=REQ-set(reader.fieldnames or [])
        if missing: raise SystemExit("Missing required columns: "+", ".join(sorted(missing)))
        rows=list(reader)
    if not rows: raise SystemExit("Empty manifest")
    for i,r in enumerate(rows,2):
        for k in REQ:
            if not r.get(k,"").strip(): raise SystemExit(f"row {i}: blank {k}; cannot guarantee grouped splits")
    # split_group is the indivisible leakage unit; product_id is also checked.
    groups=defaultdict(list)
    for r in rows: groups[(r["brand_id"],r["split_group"])].append(r)
    product_groups=defaultdict(set)
    for r in rows: product_groups[(r["brand_id"],r["product_id"])].add(r["split_group"])
    bad=[k for k,v in product_groups.items() if len(v)>1]
    if bad: raise SystemExit(f"Products span multiple split_group values; resolve first: {bad[:10]}")
    by_brand=defaultdict(list)
    for (brand,group),items in groups.items(): by_brand[brand].append((group,items))
    output={"protocol":args.protocol,"seed":args.seed,"splits":{"train":[],"validation":[],"test":[]},"limitations":[]}
    if args.protocol=="seen_brand_grouped":
        for brand,brand_groups in sorted(by_brand.items()):
            shuffled=brand_groups[:]
            random.Random(seed_for(args.seed,brand)).shuffle(shuffled)
            n=len(shuffled)
            if n<3: raise SystemExit(f"Brand {brand} has {n} groups; need >=3 for train/val/test")
            nt=max(1,round(n*args.test_fraction))
            nv=max(1,round(n*args.val_fraction))
            if nt+nv>=n: raise SystemExit(f"Not enough groups for all splits: {brand}")
            assignments={"test":shuffled[:nt],"validation":shuffled[nt:nt+nv],"train":shuffled[nt+nv:]}
            for split,parts in assignments.items():
                output["splits"][split].extend([r for _,items in parts for r in items])
        output["limitations"].append("Seen-brand generalization only; does not evaluate unseen brands.")
    else:
        held={x.strip() for x in args.heldout_brands.split(",") if x.strip()}
        if not held: raise SystemExit("--heldout-brands is required for unseen_brand")
        unknown=held-set(by_brand)
        if unknown: raise SystemExit(f"Unknown held-out brands: {sorted(unknown)}")
        if len(held)==len(by_brand): raise SystemExit("At least one training brand must remain")
        output["heldout_brands"]=sorted(held)
        output["training_brands"]=sorted(set(by_brand)-held)
        for brand,brand_groups in sorted(by_brand.items()):
            if brand in held:
                output["splits"]["test"].extend([r for _,items in brand_groups for r in items])
                continue
            shuffled=brand_groups[:]
            random.Random(seed_for(args.seed,brand)).shuffle(shuffled)
            if len(shuffled)<2: raise SystemExit(f"Training brand {brand} needs >=2 groups for train/validation")
            nv=max(1,round(len(shuffled)*args.val_fraction))
            if nv>=len(shuffled): nv=1
            output["splits"]["validation"].extend([r for _,items in shuffled[:nv] for r in items])
            output["splits"]["train"].extend([r for _,items in shuffled[nv:] for r in items])
        output["limitations"].append("Held-out brands are reserved for few-shot support/query evaluation; do not fit on their test/query rows.")
    # Hard invariant: no split_group can cross partitions.
    owner={}
    for split,items in output["splits"].items():
        for r in items:
            key=r["split_group"]
            if key in owner and owner[key]!=split: raise RuntimeError(f"Global source-group leakage: {key} crosses {owner[key]} and {split}")
            owner[key]=split
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps({"protocol":args.protocol,"counts":{k:len(v) for k,v in output["splits"].items()},"brands":len(by_brand),"heldout_brands":output.get("heldout_brands",[]),"output":str(out)},indent=2))
if __name__=="__main__":main()
