#!/usr/bin/env python3
"""Create deterministic brand-disjoint splits from a JSONL manifest."""
import argparse, json, random
from collections import defaultdict
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, default=Path("bacag_workspace/data/splits/brand_disjoint_v1.jsonl"))
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--validation-ratio", type=float, default=0.1)
    a = p.parse_args()
    if not 0 < a.test_ratio < 1 or not 0 < a.validation_ratio < 1 or a.test_ratio + a.validation_ratio >= 1:
        p.error("ratios must be positive and sum to less than 1")
    rows = [json.loads(line) for line in a.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_brand = defaultdict(list)
    hashes = defaultdict(set)
    for row in rows:
        brand = row.get("brand_id") or row.get("brand_name")
        if not brand: continue
        by_brand[str(brand)].append(row)
        if row.get("image_sha256"): hashes[row["image_sha256"]].add(str(brand))
    cross_brand_dupes = {h: b for h, b in hashes.items() if len(b) > 1}
    if cross_brand_dupes:
        raise SystemExit(f"Found {len(cross_brand_dupes)} identical image hashes assigned to multiple brands; resolve before splitting.")
    brands = sorted(by_brand)
    if len(brands) < 3: raise SystemExit("Need at least 3 distinct verified brands for train/validation/test splits.")
    rng = random.Random(a.seed)
    rng.shuffle(brands)
    n_test = max(1, round(len(brands) * a.test_ratio))
    n_val = max(1, round(len(brands) * a.validation_ratio))
    if n_test + n_val >= len(brands): raise SystemExit("Too few brands for requested ratios.")
    test, val = set(brands[:n_test]), set(brands[n_test:n_test+n_val])
    assignment = {b: ("test" if b in test else "validation" if b in val else "train") for b in brands}
    # split_group is a global source/near-duplicate identity. A duplicate
    # campaign group cannot cross partitions even when brand labels differ.
    group_splits = defaultdict(set)
    missing_groups = []
    for brand, brand_rows in by_brand.items():
        for row in brand_rows:
            group = row.get("split_group")
            if not group:
                missing_groups.append(row.get("image_id") or row.get("image_path") or "<unknown>")
            else:
                group_splits[str(group)].add(assignment[brand])
    if missing_groups:
        raise SystemExit(f"Missing global split_group IDs for {len(missing_groups)} rows; curate them before splitting.")
    leaked_groups = {group: sorted(splits) for group, splits in group_splits.items() if len(splits) > 1}
    if leaked_groups:
        raise SystemExit(f"Global source/near-duplicate groups cross splits: {list(leaked_groups.items())[:10]}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf-8") as out:
        for brand in sorted(by_brand):
            for row in by_brand[brand]:
                row["split"] = assignment[brand]
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("Brands: " + str(len(brands)) + "; train=" + str(sum(v == "train" for v in assignment.values())) + "; validation=" + str(len(val)) + "; test=" + str(len(test)))
    print(f"Wrote {a.output}. Inspect class/category balance before training; do not tune on test brands.")

if __name__ == "__main__": main()
