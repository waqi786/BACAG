#!/usr/bin/env python3
"""Estimate arithmetic few-shot capacity from source leaf-group image counts.

This is an upper-bound audit only. It does not establish product-disjoint
support/query splits because MAdVerse source metadata lacks product IDs.
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path


def audit_capacity(manifest_rows, shots=(1, 3, 5)):
    counts = Counter((row.get("brand") or "<missing_leaf_label>") for row in manifest_rows)
    result = {
        "n_images": len(manifest_rows),
        "n_source_leaf_groups": len(counts),
        "shots": {},
        "source_group_size_distribution": dict(sorted(Counter(counts.values()).items())),
        "product_disjoint_evaluation_valid": False,
        "reason": "The acquired source metadata has no stable within-leaf product IDs; image counts cannot prove distinct products.",
        "claim_boundary": "Counts are arithmetic upper bounds requiring at least k support images plus one query image. They are not valid product-disjoint few-shot episodes.",
    }
    for k in shots:
        if k < 1:
            raise ValueError("shot counts must be positive")
        eligible = {label: count for label, count in counts.items() if count >= k + 1}
        result["shots"][str(k)] = {
            "minimum_images_per_group": k + 1,
            "eligible_leaf_groups": len(eligible),
            "total_leaf_groups": len(counts),
            "eligible_group_ids": sorted(eligible),
            "not_product_disjoint": True,
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", default="artifacts/madverse_archive_audit/fewshot_capacity.json")
    ap.add_argument("--shots", default="1,3,5")
    args = ap.parse_args()
    with open(args.manifest, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit("Empty image manifest")
    shots = tuple(sorted({int(x) for x in args.shots.split(",")}))
    report = audit_capacity(rows, shots)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "shots"} | {"shots": {
        k: {kk:vv for kk,vv in v.items() if kk != "eligible_group_ids"}
        for k,v in report["shots"].items()
    }}, indent=2))


if __name__ == "__main__":
    main()
