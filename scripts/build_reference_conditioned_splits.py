#!/usr/bin/env python3
"""Build product-disjoint target splits with a separate, non-target support pool.

Every product receives a support image from one source group. All remaining
source groups for that product are assigned to exactly one target partition.
Thus product identity never appears among train/validation/test targets, and
support images are never themselves targets. The support pool supplies both
the same-product crop and k different-product brand-style references.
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


def _choose_products(products, seed, key):
    names = sorted(products)
    random.Random(stable_seed(seed, key)).shuffle(names)
    return names


def build_splits(rows, protocol, seed=20261208, brand_shots=1,
                 heldout_brands=None, min_query_products=3,
                 min_train_products=3):
    if min_query_products < 1 or min_train_products < 1:
        raise ValueError("min_query_products and min_train_products must be at least 1")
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
        product_ids = sorted(products)
        query_products = [
            product for product in product_ids if len(products[product]) >= 2
        ]
        support_only_products = [
            product for product in product_ids if len(products[product]) < 2
        ]

        if len(product_ids) < brand_shots + 1:
            raise ValueError(
                f"brand {brand} has only {len(product_ids)} support product IDs; "
                f"{brand_shots + 1} are required for {brand_shots}-shot brand support"
            )

        if is_held:
            if len(query_products) < min_query_products:
                raise ValueError(
                    f"held-out brand {brand} has only {len(query_products)} query products; "
                    f"at least {min_query_products} are required"
                )
            assignments = {product: "heldout_brand" for product in query_products}
        elif protocol == "seen_brand":
            minimum = min_train_products + 2 * min_query_products
            if len(query_products) < minimum:
                raise ValueError(
                    f"brand {brand} has only {len(query_products)} products with separate "
                    f"support/target views; at least {minimum} are required "
                    f"({min_train_products} train, {min_query_products} validation, "
                    f"{min_query_products} test)"
                )
            ordered = _choose_products(query_products, seed, f"{brand}|seen-target-products")
            validation_products = set(ordered[:min_query_products])
            test_products = set(ordered[min_query_products:2 * min_query_products])
            assignments = {
                product: (
                    "validation" if product in validation_products
                    else "test" if product in test_products
                    else "train"
                )
                for product in query_products
            }
        else:
            minimum = min_train_products + min_query_products
            if len(query_products) < minimum:
                raise ValueError(
                    f"base brand {brand} has only {len(query_products)} products with separate "
                    f"support/target views; at least {minimum} are required "
                    f"({min_train_products} train, {min_query_products} validation)"
                )
            ordered = _choose_products(query_products, seed, f"{brand}|base-target-products")
            validation_products = set(ordered[:min_query_products])
            assignments = {
                product: ("validation" if product in validation_products else "train")
                for product in query_products
            }

        for product in product_ids:
            groups = products[product]
            group_names = _choose_groups(groups, seed, f"{brand}|{product}")
            support_group = group_names[0]
            for row in groups[support_group]:
                output.append({**row, "split": "support"})
            if product not in assignments:
                excluded.append({
                    "brand_id": brand,
                    "product_id": product,
                    "reason": "single_source_group_support_only_no_independent_query_view",
                })
                continue
            target_split = assignments[product]
            for group in group_names[1:]:
                for row in groups[group]:
                    output.append({**row, "split": target_split})

        counts = CounterLike()
        for product, target_split in assignments.items():
            counts[target_split] += 1
        brand_capacity[brand] = {
            "n_products": len(products),
            "support_product_ids": len(products),
            "target_products_by_split": dict(counts),
            "support_only_products": len(support_only_products),
            "minimum_query_products": min_query_products,
            "minimum_train_products": min_train_products,
        }

        if is_held and counts["heldout_brand"] < min_query_products:
            raise ValueError(f"held-out brand {brand} has insufficient query products")
        if not is_held and counts["train"] < min_train_products:
            raise ValueError(f"brand {brand} has insufficient training products")

    # A source/near-duplicate group is a globally unique, indivisible unit.
    group_owner = {}
    for row in output:
        key = row["split_group"]
        prior = group_owner.setdefault(key, row["split"])
        if prior != row["split"]:
            raise RuntimeError(
                f"global source-group leakage: {key} in {prior} and {row['split']}"
            )

    # Product identities may appear in support plus exactly one target split,
    # never in multiple target partitions.
    target_owners = defaultdict(set)
    for row in output:
        if row["split"] != "support":
            target_owners[(row["brand_id"], row["product_id"])].add(row["split"])
    for product_key, splits in target_owners.items():
        if len(splits) > 1:
            raise RuntimeError(f"product identity crosses target partitions: {product_key}: {sorted(splits)}")

    return output, {
        "protocol": protocol,
        "seed": seed,
        "brand_shots": brand_shots,
        "min_query_products": min_query_products,
        "min_train_products": min_train_products,
        "heldout_brands": sorted(heldout_brands),
        "brand_capacity": brand_capacity,
        "support_only_products": excluded,
        "n_rows": len(output),
        "n_splits": {
            split: sum(row["split"] == split for row in output)
            for split in ("train", "validation", "test", "support", "heldout_brand")
        },
        "design_note": (
            "Every product has a support-only source group. Remaining source groups "
            "for that product belong to one target partition only. Support images "
            "are conditioning inputs and never gradient targets. Both brand-style "
            "and same-product references are drawn from the support pool."
        ),
    }


class CounterLike(dict):
    def __missing__(self, key):
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--protocol", choices=["seen_brand", "unseen_brand"], required=True)
    ap.add_argument("--heldout-brands", default="")
    ap.add_argument("--brand-shots", type=int, choices=SHOTS, default=1)
    ap.add_argument("--min-query-products", type=int, default=3)
    ap.add_argument("--min-train-products", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    rows = read_rows(args.input)
    held = [x.strip() for x in args.heldout_brands.split(",") if x.strip()]
    split_rows, report = build_splits(
        rows, args.protocol, args.seed, args.brand_shots, held,
        min_query_products=args.min_query_products,
        min_train_products=args.min_train_products,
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
