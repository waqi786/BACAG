#!/usr/bin/env python3
"""Build split manifests that are actually feasible for BACAG's two reference roles.

A product identity may intentionally span partitions because the query-specific
product-reference channel needs a different image of the same product. The
indivisible leakage unit is source/near-duplicate split_group, not product_id.
Brand-style support remains product-disjoint from each query.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

REQUIRED = {"image_path", "brand_id", "product_id", "split_group"}
SHOTS = (1, 3, 5)


def stable_seed(seed: int, key: str) -> int:
    return int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:16], 16)


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("empty manifest")
    seen = set()
    for line, row in enumerate(rows, 2):
        for key in REQUIRED:
            row[key] = (row.get(key) or "").strip()
            if not row[key]:
                raise ValueError(f"line {line}: blank {key}")
        if row["image_path"] in seen:
            raise ValueError(f"line {line}: duplicate image_path {row['image_path']}")
        seen.add(row["image_path"])
    return rows


def grouped_products(rows):
    result = defaultdict(lambda: defaultdict(list))
    for row in rows:
        result[row["brand_id"]][row["product_id"]].append(row)
    for brand in result:
        for product in result[brand]:
            groups = defaultdict(list)
            for row in result[brand][product]:
                groups[row["split_group"]].append(row)
            result[brand][product] = groups
    return result


def _choose_groups(groups, seed, key):
    names = sorted(groups)
    random.Random(stable_seed(seed, key)).shuffle(names)
    return names


def build_splits(rows, protocol, seed=20261208, brand_shots=1, heldout_brands=None,
                 min_query_products=3):
    if min_query_products < 1:
        raise ValueError("min_query_products must be at least 1")
    if brand_shots not in SHOTS:
        raise ValueError(f"brand_shots must be one of {SHOTS}")
    heldout_brands = set(heldout_brands or [])
    grouped = grouped_products(rows)
    known_brands = set(grouped)

    if protocol == "unseen_brand":
        if not heldout_brands:
            raise ValueError("unseen_brand requires explicit heldout_brands")
        unknown = heldout_brands - known_brands
        if unknown:
            raise ValueError(f"unknown held-out brands: {sorted(unknown)}")
        if heldout_brands == known_brands:
            raise ValueError("at least one base training brand must remain")
    elif protocol != "seen_brand":
        raise ValueError("protocol must be seen_brand or unseen_brand")

    output = []
    excluded = []
    brand_capacity = {}

    for brand in sorted(grouped):
        products = grouped[brand]
        is_held = protocol == "unseen_brand" and brand in heldout_brands
        eligible_query_products = 0
        product_ids = sorted(products)

        for product in product_ids:
            groups = products[product]
            group_names = _choose_groups(groups, seed, f"{brand}|{product}")
            if is_held:
                # A held-out query needs one support view of the same product
                # plus at least one separate query/source group.
                if len(group_names) < 2:
                    for group in group_names:
                        output.extend({**row, "split": "support"} for row in groups[group])
                    excluded.append({"brand_id": brand, "product_id": product,
                                     "reason": "fewer_than_two_source_groups_for_product_reference"})
                    continue
                support_group = group_names[0]
                for row in groups[support_group]:
                    output.append({**row, "split": "support"})
                for group in group_names[1:]:
                    for row in groups[group]:
                        output.append({**row, "split": "heldout_brand"})
                eligible_query_products += 1
            else:
                # Seen-brand training requires two distinct train source groups
                # for a train target/product reference pair. Validation and test
                # each require a different query group and reuse only train refs.
                if protocol == "seen_brand" and len(group_names) >= 4:
                    train_groups = group_names[:2]
                    val_group, test_group = group_names[2], group_names[3]
                    for group in train_groups + group_names[4:]:
                        for row in groups[group]:
                            output.append({**row, "split": "train"})
                    for row in groups[val_group]:
                        output.append({**row, "split": "validation"})
                    for row in groups[test_group]:
                        output.append({**row, "split": "test"})
                    eligible_query_products += 1
                elif protocol == "unseen_brand" and len(group_names) >= 3:
                    # Base brands need train references and a validation query;
                    # the held-out-brand test is reserved for the support/query pool.
                    for group in group_names[:2] + group_names[3:]:
                        for row in groups[group]:
                            output.append({**row, "split": "train"})
                    for row in groups[group_names[2]]:
                        output.append({**row, "split": "validation"})
                    eligible_query_products += 1
                else:
                    # Keep insufficient products available as style references,
                    # but do not create queries without an independent product view.
                    for group in group_names:
                        for row in groups[group]:
                            output.append({**row, "split": "train"})
                    minimum = 4 if protocol == "seen_brand" else 3
                    excluded.append({"brand_id": brand, "product_id": product,
                                     "reason": f"fewer_than_{minimum}_source_groups_for_reference_conditioned_query_protocol"})

        brand_capacity[brand] = {
            "n_products": len(products),
            "eligible_query_products": eligible_query_products,
            "support_product_ids": len(products),
            "minimum_query_products": min_query_products,
        }
        if eligible_query_products < min_query_products:
            raise ValueError(
                f"brand {brand} has only {eligible_query_products} eligible query products; "
                f"at least {min_query_products} are required for a minimally useful evaluation split"
            )
        if is_held and len(products) < brand_shots + 1:
            raise ValueError(
                f"held-out brand {brand} has only {len(products)} support product IDs; "
                f"{brand_shots + 1} are required for {brand_shots}-shot product-disjoint brand support"
            )
        if is_held and eligible_query_products < 1:
            raise ValueError(
                f"held-out brand {brand} has no product with separate support and query source groups"
            )
        if not is_held:
            if len(products) < brand_shots + 1:
                raise ValueError(
                    f"brand {brand} has {len(products)} product IDs; "
                    f"{brand_shots + 1} are required for {brand_shots}-shot style support"
                )
            if eligible_query_products == 0:
                raise ValueError(f"brand {brand} has no eligible reference-conditioned query products")

    # A source/near-duplicate group is indivisible; product identity is allowed
    # to span splits only for the explicitly documented same-product channel.
    group_owner = {}
    for row in output:
        key = row["split_group"]
        prior = group_owner.setdefault(key, row["split"])
        if prior != row["split"]:
            raise RuntimeError(f"source group leakage: {key} in {prior} and {row['split']}")

    return output, {
        "protocol": protocol,
        "seed": seed,
        "brand_shots": brand_shots,
        "min_query_products": min_query_products,
        "heldout_brands": sorted(heldout_brands),
        "brand_capacity": brand_capacity,
        "excluded_product_queries": excluded,
        "n_rows": len(output),
        "n_splits": {s: sum(r["split"] == s for r in output)
                     for s in ("train", "validation", "test", "support", "heldout_brand")},
        "design_note": (
            "split_group is the indivisible leakage unit. product_id intentionally "
            "spans train/evaluation only for the separate same-product reference "
            "channel; brand-style references must use other product IDs."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--protocol", choices=["seen_brand", "unseen_brand"], required=True)
    ap.add_argument("--heldout-brands", default="")
    ap.add_argument("--brand-shots", type=int, choices=SHOTS, default=1)
    ap.add_argument("--min-query-products", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    rows = read_rows(args.input)
    held = [x.strip() for x in args.heldout_brands.split(",") if x.strip()]
    split_rows, report = build_splits(
        rows, args.protocol, args.seed, args.brand_shots, held,
        min_query_products=args.min_query_products
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(split_rows[0].keys()))
        writer.writeheader()
        writer.writerows(split_rows)
    report_path = output.with_suffix(output.suffix + ".summary.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(output), "summary": str(report_path), **report}, indent=2))


if __name__ == "__main__":
    main()
