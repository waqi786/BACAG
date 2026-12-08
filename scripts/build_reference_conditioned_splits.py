#!/usr/bin/env python3
"""Build product-disjoint target splits with a separate, non-target support pool.

Every product receives a support image from one source group. Its support
image is assigned to the matching target partition's support pool
(train_support, validation_support, test_support, or heldout_support). All
remaining source groups for that product are assigned to exactly one target
partition. Support pools are isolated, so validation/test references are not
exposed to training as conditioning images.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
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
    effective_train_min = max(min_train_products, brand_shots + 1)
    effective_query_min = max(min_query_products, brand_shots + 1)
    support_for_target = {
        "train": "train_support",
        "validation": "validation_support",
        "test": "test_support",
        "heldout_brand": "heldout_support",
    }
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
            minimum = effective_train_min + 2 * effective_query_min
            if len(query_products) < minimum:
                raise ValueError(
                    f"brand {brand} has only {len(query_products)} products with separate "
                    f"support/target views; at least {minimum} are required "
                    f"({effective_train_min} train, {effective_query_min} validation, "
                    f"{effective_query_min} test; each support pool needs at least "
                    f"{brand_shots + 1} distinct products for {brand_shots}-shot style references)"
                )
            ordered = _choose_products(query_products, seed, f"{brand}|seen-target-products")
            validation_products = set(ordered[:effective_query_min])
            test_products = set(ordered[effective_query_min:2 * effective_query_min])
            assignments = {
                product: (
                    "validation" if product in validation_products
                    else "test" if product in test_products
                    else "train"
                )
                for product in query_products
            }
        else:
            minimum = effective_train_min + effective_query_min
            if len(query_products) < minimum:
                raise ValueError(
                    f"base brand {brand} has only {len(query_products)} products with separate "
                    f"support/target views; at least {minimum} are required "
                    f"({effective_train_min} train, {effective_query_min} validation; each support "
                    f"pool needs at least {brand_shots + 1} distinct products)"
                )
            ordered = _choose_products(query_products, seed, f"{brand}|base-target-products")
            validation_products = set(ordered[:effective_query_min])
            assignments = {
                product: ("validation" if product in validation_products else "train")
                for product in query_products
            }

        support_only_pool = {}
        if is_held:
            for product in support_only_products:
                support_only_pool[product] = "heldout_support"
        else:
            candidate_pools = (
                ["train_support", "validation_support"]
                if protocol == "unseen_brand"
                else ["train_support", "validation_support", "test_support"]
            )
            pool_counts = {
                pool: sum(support_for_target[target] == pool for target in assignments.values())
                for pool in candidate_pools
            }
            for product in _choose_products(support_only_products, seed, f"{brand}|support-only-products"):
                chosen = min(
                    candidate_pools,
                    key=lambda pool: (pool_counts[pool], stable_seed(seed, f"{brand}|{product}|{pool}")),
                )
                support_only_pool[product] = chosen
                pool_counts[chosen] += 1

        support_pool_products = defaultdict(set)
        for product in product_ids:
            groups = products[product]
            group_names = _choose_groups(groups, seed, f"{brand}|{product}")
            support_group = group_names[0]
            target_split = assignments.get(product)
            support_split = support_for_target[target_split] if target_split else support_only_pool[product]
            support_pool_products[support_split].add(product)
            for row in groups[support_group]:
                output.append({**row, "split": support_split})
            if target_split is None:
                excluded.append({
                    "brand_id": brand,
                    "product_id": product,
                    "reason": "single_source_group_support_only_no_independent_query_view",
                    "support_split": support_split,
                })
                continue
            for group in group_names[1:]:
                for row in groups[group]:
                    output.append({**row, "split": target_split})

        required_pools = (
            ["heldout_support"] if is_held
            else ["train_support", "validation_support"] if protocol == "unseen_brand"
            else ["train_support", "validation_support", "test_support"]
        )
        for pool in required_pools:
            if len(support_pool_products[pool]) < brand_shots + 1:
                raise ValueError(
                    f"brand {brand} support pool {pool} has only {len(support_pool_products[pool])} "
                    f"distinct products; {brand_shots + 1} are required for {brand_shots}-shot style support"
                )

        counts = Counter()
        for product, target_split in assignments.items():
            counts[target_split] += 1
        brand_capacity[brand] = {
            "n_products": len(products),
            "support_product_ids": len(products),
            "target_products_by_split": dict(counts),
            "support_only_products": len(support_only_products),
            "minimum_query_products": min_query_products,
            "minimum_train_products": min_train_products,
            "effective_query_products": effective_query_min,
            "effective_train_products": effective_train_min,
            "support_product_ids_by_pool": {pool: len(ids) for pool, ids in support_pool_products.items()},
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
        if not row["split"].endswith("_support"):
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
        "effective_query_products": effective_query_min,
        "effective_train_products": effective_train_min,
        "heldout_brands": sorted(heldout_brands),
        "brand_capacity": brand_capacity,
        "support_only_products": excluded,
        "n_rows": len(output),
        "n_splits": {
            split: sum(row["split"] == split for row in output)
            for split in ("train", "validation", "test", "train_support", "validation_support", "test_support", "heldout_support", "heldout_brand")
        },
        "design_note": (
            "Every product has a support-only source group. Remaining source groups "
            "for that product belong to one target partition only. Support images "
            "are conditioning inputs and never gradient targets. Both brand-style "
            "and same-product references are drawn from the matching partition-specific support pool."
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
