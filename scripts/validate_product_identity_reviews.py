#!/usr/bin/env python3
"""Validate two-reviewer product-identity decisions before creating gold IDs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

DECISIONS = {
    "same_product",
    "different_product",
    "same_campaign_different_product",
    "uncertain",
}
REQUIRED = {
    "image_id_a", "image_id_b", "reviewer_1_decision", "reviewer_1_id",
    "reviewer_2_decision", "reviewer_2_id", "adjudicated_decision",
    "adjudicator_id", "normalized_brand_id", "same_product_id",
    "campaign_or_near_duplicate_group_id", "evidence_reference",
}


def validate_reviews(rows):
    errors = []
    if not rows:
        return {"rows": 0, "unique_pairs": 0, "counts": {}, "errors": ["no identity review pairs found"]}
    seen_pairs = set()
    image_identity = {}
    counts = Counter()
    for line_no, row in enumerate(rows, 2):
        missing = REQUIRED - set(row)
        if missing:
            errors.append(f"line {line_no}: missing columns {sorted(missing)}")
            continue
        a, b = row["image_id_a"].strip(), row["image_id_b"].strip()
        if not a or not b or a == b:
            errors.append(f"line {line_no}: pair must contain two distinct image IDs")
            continue
        pair = tuple(sorted((a, b)))
        if pair in seen_pairs:
            errors.append(f"line {line_no}: duplicate image pair {pair}")
        seen_pairs.add(pair)

        d1, d2 = row["reviewer_1_decision"].strip(), row["reviewer_2_decision"].strip()
        r1, r2 = row["reviewer_1_id"].strip(), row["reviewer_2_id"].strip()
        adjudicated = row["adjudicated_decision"].strip()
        adjudicator = row["adjudicator_id"].strip()
        brand = row["normalized_brand_id"].strip()
        product = row["same_product_id"].strip()
        campaign = row["campaign_or_near_duplicate_group_id"].strip()
        evidence = row["evidence_reference"].strip()

        for label, decision in (("reviewer_1_decision", d1), ("reviewer_2_decision", d2)):
            if decision and decision not in DECISIONS:
                errors.append(f"line {line_no}: invalid {label} {decision!r}")
        if d1 and not r1:
            errors.append(f"line {line_no}: reviewer_1_id required when reviewer_1_decision is present")
        if d2 and not r2:
            errors.append(f"line {line_no}: reviewer_2_id required when reviewer_2_decision is present")
        if r1 and r2 and r1 == r2:
            errors.append(f"line {line_no}: two independent reviewer IDs must differ")

        if not adjudicated:
            if brand or product or campaign:
                errors.append(f"line {line_no}: identity IDs cannot be assigned before adjudication")
            counts["pending_adjudication"] += 1
            continue
        if adjudicated not in DECISIONS:
            errors.append(f"line {line_no}: invalid adjudicated_decision {adjudicated!r}")
            continue
        if not d1 or not d2 or not r1 or not r2:
            errors.append(f"line {line_no}: adjudication requires two completed independent reviews")
            continue
        disagreement = d1 != d2
        override = adjudicated not in {d1, d2} if disagreement else adjudicated != d1
        if (disagreement or override) and not adjudicator:
            errors.append(f"line {line_no}: disagreement/override requires adjudicator_id")
        if not disagreement and not override and adjudicator:
            counts["unnecessary_adjudicator"] += 1

        if adjudicated == "same_product":
            if not brand or not product or not evidence:
                errors.append(f"line {line_no}: same_product requires brand ID, product ID, and evidence")
            else:
                for image_id in (a, b):
                    previous = image_identity.get(image_id)
                    current = (brand, product)
                    if previous is not None and previous != current:
                        errors.append(f"line {line_no}: image {image_id} has conflicting brand/product assignments {previous} vs {current}")
                    image_identity[image_id] = current
        elif adjudicated == "same_campaign_different_product":
            if not brand or not campaign or not evidence:
                errors.append(f"line {line_no}: same_campaign_different_product requires brand ID, campaign group, and evidence")
            if product:
                errors.append(f"line {line_no}: different products must not share a same_product_id")
            for image_id in (a, b):
                previous = image_identity.get(image_id)
                if previous is not None and previous[0] != brand:
                    errors.append(f"line {line_no}: image {image_id} has conflicting brand assignment {previous[0]} vs {brand}")
            left_identity, right_identity = image_identity.get(a), image_identity.get(b)
            if left_identity is not None and right_identity is not None and left_identity == right_identity:
                errors.append(f"line {line_no}: same_campaign_different_product pair shares an existing product assignment")
        elif adjudicated == "different_product":
            if not brand or not evidence:
                errors.append(f"line {line_no}: different_product requires brand ID and evidence")
            if product:
                errors.append(f"line {line_no}: non-same_product decision must not assign same_product_id")
            for image_id in (a, b):
                previous = image_identity.get(image_id)
                if previous is not None and previous[0] != brand:
                    errors.append(f"line {line_no}: image {image_id} has conflicting brand assignment {previous[0]} vs {brand}")
            left_identity, right_identity = image_identity.get(a), image_identity.get(b)
            if left_identity is not None and right_identity is not None and left_identity == right_identity:
                errors.append(f"line {line_no}: pair marked different_product shares an existing product assignment")
        else:
            if product or brand or campaign:
                errors.append(f"line {line_no}: uncertain pair must not assign brand, product, or campaign IDs")

        counts[adjudicated] += 1

    return {"rows": len(rows), "unique_pairs": len(seen_pairs), "counts": dict(counts), "errors": errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="")
    args = ap.parse_args()
    with Path(args.input).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    report = validate_reviews(rows)
    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
