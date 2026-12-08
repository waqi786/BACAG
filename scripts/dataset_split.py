import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def bucket(key, salt):
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest(), 16) % 100


def assign(rows, salt="bacag-v1", heldout_brand_pct=10, test_product_pct=20, val_product_pct=10):
    brand_split = {}
    for r in rows:
        b = r["brand_id"]
        if b not in brand_split:
            brand_split[b] = "heldout_brand" if bucket(b, salt) < heldout_brand_pct else "seen_brand"
    out = []
    for r in rows:
        if brand_split[r["brand_id"]] == "heldout_brand":
            split = "test_heldout_brand"
        else:
            p = bucket(r["product_id"], salt + "-product")
            if p < test_product_pct:
                split = "test_product_disjoint"
            elif p < test_product_pct + val_product_pct:
                split = "val"
            else:
                split = "train"
        out.append(dict(r, split=split))
    return out


def check_leakage(rows):
    errors = []
    prod_splits = defaultdict(set)
    brand_splits = defaultdict(set)
    for r in rows:
        prod_splits[r["product_id"]].add(r["split"])
        brand_splits[r["brand_id"]].add(r["split"])
    for p, s in prod_splits.items():
        if len(s) > 1:
            errors.append(f"product {p} appears in {sorted(s)}")
    for b, s in brand_splits.items():
        if "test_heldout_brand" in s and len(s) > 1:
            errors.append(f"held-out brand {b} also appears in {sorted(s)}")
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description="Assign leakage-safe splits to an annotation JSONL and report leakage.")
    ap.add_argument("annotations", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--salt", default="bacag-v1")
    args = ap.parse_args(argv)
    rows = [json.loads(l) for l in args.annotations.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = assign(rows, salt=args.salt)
    errors = check_leakage(out)
    args.output.write_text("\n".join(json.dumps(r) for r in out) + "\n", encoding="utf-8")
    counts = defaultdict(int)
    for r in out:
        counts[r["split"]] += 1
    print(json.dumps({"counts": dict(counts), "leakage_errors": errors}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
