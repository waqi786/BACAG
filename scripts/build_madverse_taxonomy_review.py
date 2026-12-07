#!/usr/bin/env python3
"""Build a human-review queue for MAdVerse source hierarchy leaf labels.

No parent-brand or product identity is inferred automatically. Every row
requires evidence-backed human normalization before it can be used as brand_id.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path


def build_review_queue(manifest_rows):
    grouped = defaultdict(list)
    for row in manifest_rows:
        leaf = (row.get("brand") or "").strip()
        if not leaf:
            leaf = "<missing_leaf_label>"
        grouped[leaf].append(row)
    output = []
    for leaf, rows in sorted(grouped.items(), key=lambda item: item[0].casefold()):
        categories = sorted({r.get("category", "") for r in rows if r.get("category")})
        subcategories = sorted({r.get("subcategory", "") for r in rows if r.get("subcategory")})
        hashes = {r.get("sha256", "") for r in rows if r.get("sha256")}
        key = hashlib.sha256(leaf.casefold().encode("utf-8")).hexdigest()[:10]
        output.append({
            "source_leaf_id": f"madverse_leaf_{key}",
            "source_leaf_label": leaf,
            "source_categories": "|".join(categories),
            "source_subcategories": "|".join(subcategories),
            "image_count": len(rows),
            "unique_sha256_count": len(hashes),
            "candidate_parent_brand": "",
            "entity_type": "pending_review",
            "normalized_brand_id": "",
            "review_status": "pending",
            "evidence_url_or_reference": "",
            "reviewer_id": "",
            "review_notes": "",
        })
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="Full MAdVerse image_manifest.csv")
    ap.add_argument("--output", default="artifacts/madverse_taxonomy_review.csv")
    ap.add_argument("--summary", default="artifacts/madverse_taxonomy_review_summary.json")
    args = ap.parse_args()
    with open(args.manifest, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit("Empty image manifest")
    queue = build_review_queue(rows)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(queue[0]))
        writer.writeheader(); writer.writerows(queue)
    summary = {
        "source_images": len(rows),
        "source_leaf_groups": len(queue),
        "groups_pending_human_review": sum(r["review_status"] == "pending" for r in queue),
        "normalized_brand_ids_assigned": sum(bool(r["normalized_brand_id"]) for r in queue),
        "warning": "No corporate brand, product line, or product identity is inferred by this script.",
    }
    target = Path(args.summary); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
