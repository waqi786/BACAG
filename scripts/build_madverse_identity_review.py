#!/usr/bin/env python3
"""Create an image-level review sheet for brand/product identity and split groups.

Only source paths, metadata labels and cryptographic duplicate groups are
populated. Corporate brand IDs, product IDs and campaign/near-duplicate groups
remain blank until evidence-backed human review.
"""
from __future__ import annotations
import argparse, csv, hashlib
from collections import Counter
from pathlib import Path, PurePosixPath


def build_identity_review(manifest_rows):
    hash_counts = Counter(r.get("sha256", "") for r in manifest_rows if r.get("sha256"))
    output = []
    for row in sorted(manifest_rows, key=lambda r: r.get("relative_path", "").casefold()):
        normalized_path = row.get("relative_path", "")
        archive_member = (row.get("archive_member") or "").replace("\\", "/")
        member_parts = list(PurePosixPath(archive_member).parts)
        if "Advert_Gallery" in member_parts:
            member_parts = member_parts[member_parts.index("Advert_Gallery") + 1:]
        local_relative_path = "/".join(member_parts) if member_parts else normalized_path
        image_id = "madverse_img_" + hashlib.sha256(normalized_path.casefold().encode("utf-8")).hexdigest()[:12]
        digest = row.get("sha256", "")
        output.append({
            "image_id": image_id,
            "relative_path": local_relative_path,
            "normalized_relative_path": normalized_path,
            "archive_member": archive_member,
            "image_sha256": digest,
            "exact_duplicate_group_id": "sha256_" + digest if digest and hash_counts[digest] > 1 else "",
            "source_leaf_label": row.get("brand", ""),
            "source_category": row.get("category", ""),
            "source_subcategory": row.get("subcategory", ""),
            "candidate_parent_brand": "",
            "normalized_brand_id": "",
            "product_id": "",
            "campaign_or_near_duplicate_group_id": "",
            "split_group_id": "",
            "rights_review_status": "review_pending",
            "identity_review_status": "pending",
            "evidence_reference": "",
            "reviewer_id": "",
            "review_notes": "",
        })
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", default="artifacts/madverse_archive_audit/identity_review.csv")
    args = ap.parse_args()
    with open(args.manifest, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit("Empty image manifest")
    review = build_identity_review(rows)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review[0]))
        writer.writeheader(); writer.writerows(review)
    print({
        "image_rows": len(review),
        "images_in_exact_duplicate_groups": sum(bool(r["exact_duplicate_group_id"]) for r in review),
        "normalized_brand_ids_assigned": 0,
        "product_ids_assigned": 0,
        "split_group_ids_assigned": 0,
        "output": str(out),
    })


if __name__ == "__main__":
    main()
