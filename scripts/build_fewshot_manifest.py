#!/usr/bin/env python3
"""Build deterministic few-shot support/query manifests from a curated CSV.

Required CSV columns: image_path, brand_id, product_id.
Optional columns are preserved. The script does not invent labels or inspect image
semantics. It creates per-brand support/query partitions for 1/3/5-shot evaluation.
Brands with too few remaining query images are explicitly marked unevaluable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

REQUIRED = {"image_path", "brand_id", "product_id"}


def stable_seed(seed: int, brand: str, shot: int, repeat: int) -> int:
    payload = f"{seed}|{brand}|{shot}|{repeat}".encode()
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Curated CSV manifest")
    parser.add_argument("--output", required=True, help="Output JSON manifest")
    parser.add_argument("--shots", default="1,3,5")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--min-query", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--image-root", default=None, help="Optional root used to verify every image path")
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED - fields
        if missing:
            raise SystemExit(f"Missing required columns: {sorted(missing)}")
        rows = list(reader)

    by_brand = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["brand_id"].strip(), row["image_path"].strip())
        if not all(key):
            raise SystemExit(f"Blank brand_id/image_path row: {row}")
        if not row["product_id"].strip():
            raise SystemExit(f"Blank product_id; cannot guarantee product-disjoint support/query: {row}")
        if args.image_root and not (Path(args.image_root) / row["image_path"]).is_file():
            raise SystemExit("Image path does not exist under --image-root: " + row["image_path"])
        if key in seen:
            raise SystemExit(f"Duplicate brand/image row: {key}")
        seen.add(key)
        by_brand[key[0]].append(row)

    shots = sorted({int(x) for x in args.shots.split(",")})
    if not shots or min(shots) < 1 or args.repeats < 1:
        raise SystemExit("shots and repeats must be positive")

    output = {
        "protocol": "within-brand few-shot support/query; product-disjoint by curated product_id",
        "guarantees": ["support/query product_id disjoint within each brand and repeat"],
        "limitations": ["does not create an outer unseen-brand train/validation/test split", "product_id correctness depends on human/source curation", "near-duplicate leakage requires split_group audit"],
        "seed": args.seed,
        "shots": shots,
        "repeats": args.repeats,
        "brands": {},
    }

    for brand, brand_rows in sorted(by_brand.items()):
        # Group by product so that multiple views of the same product cannot leak
        # between support and query. A support shot is one distinct product group.
        groups = defaultdict(list)
        for row in brand_rows:
            groups[row["product_id"].strip()].append(row)
        group_ids = sorted(groups)
        brand_result = {"images": len(brand_rows), "product_groups": len(group_ids), "conditions": {}}

        for shot in shots:
            repeats = []
            if len(group_ids) - shot < args.min_query:
                brand_result["conditions"][str(shot)] = {
                    "status": "not_evaluable",
                    "reason": f"need at least {shot + args.min_query} distinct product groups; found {len(group_ids)}",
                }
                continue
            for repeat in range(args.repeats):
                rng = random.Random(stable_seed(args.seed, brand, shot, repeat))
                shuffled = group_ids[:]
                rng.shuffle(shuffled)
                support_groups = shuffled[:shot]
                query_groups = shuffled[shot:]
                support_rows = [row for gid in support_groups for row in groups[gid]]
                query_rows = [row for gid in query_groups for row in groups[gid]]
                support_ids = {row["product_id"].strip() for row in support_rows}
                query_ids = {row["product_id"].strip() for row in query_rows}
                if support_ids & query_ids:
                    raise RuntimeError(f"Product leakage detected for brand={brand}, shot={shot}, repeat={repeat}")
                repeats.append({
                    "repeat": repeat,
                    "support": support_rows,
                    "query": query_rows,
                    "support_product_ids": sorted(support_ids),
                    "query_product_ids": sorted(query_ids),
                })
            brand_result["conditions"][str(shot)] = {"status": "ready", "repeats": repeats}
        output["brands"][brand] = brand_result

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "brands": len(by_brand),
        "rows": len(rows),
        "ready_conditions": sum(
            c.get("status") == "ready"
            for b in output["brands"].values()
            for c in b["conditions"].values()
        ),
        "output": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
