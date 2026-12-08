"""Leakage-aware independent reference sampling for BACAG.

The manifest is human-curated. This module never infers product identity from
visual similarity or filenames.
"""
from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AdRecord:
    image_path: str
    brand_id: str
    product_id: str
    split: str
    split_group: str
    scene_prompt: str = ""


@dataclass(frozen=True)
class ReferenceTriplet:
    target: AdRecord
    brand_reference: AdRecord
    product_reference: AdRecord


def load_ad_manifest(path: str | Path, image_root: str | Path | None = None) -> list[AdRecord]:
    required = {"image_path", "brand_id", "product_id", "split", "split_group"}
    root = Path(image_root) if image_root else None
    records: list[AdRecord] = []
    seen: set[str] = set()
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest missing columns: {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            values = {key: (row.get(key) or "").strip() for key in required}
            if not all(values.values()):
                raise ValueError(f"blank required value at CSV line {line}")
            if values["split"] not in {"train", "validation", "test", "heldout_brand", "train_support", "validation_support", "test_support", "heldout_support"}:
                raise ValueError(f"invalid split at CSV line {line}: {values['split']}")
            if values["image_path"] in seen:
                raise ValueError(f"duplicate image_path: {values['image_path']}")
            seen.add(values["image_path"])
            if root is not None and not (root / values["image_path"]).is_file():
                raise ValueError(f"missing image: {root / values['image_path']}")
            values["scene_prompt"] = (row.get("scene_prompt") or "").strip()
            records.append(AdRecord(**values))
    if not records:
        raise ValueError("empty manifest")
    _validate_group_splits(records)
    return records


def _validate_group_splits(records: list[AdRecord]) -> None:
    owners: dict[str, str] = {}
    for row in records:
        # split_group is a global source/near-duplicate identity, not a
        # brand-scoped label. Cross-brand duplicates must remain in one split.
        key = row.split_group
        prior = owners.setdefault(key, row.split)
        if prior != row.split:
            raise ValueError(f"near-duplicate split-group leakage: {key} in {prior} and {row.split}")


def _stable_rng(seed: int, target_path: str, purpose: str) -> random.Random:
    raw = f"{seed}|{target_path}|{purpose}".encode()
    return random.Random(int(hashlib.sha256(raw).hexdigest()[:16], 16))


def build_reference_triplets(
    records: list[AdRecord],
    target_split: str = "train",
    seed: int = 2026,
) -> list[ReferenceTriplet]:
    """Build independent references with strict, declared reference pools.

    All target partitions use an isolated support pool. Support records are
    never gradient-training targets, and evaluation support is never exposed
    to training as a conditioning image. Brand reference: different
    image, same brand but a different product, selected reference split, and
    different split_group from target. This makes brand-style support product-
    disjoint from the query. Product reference is a separate side-channel input:
    different image, same brand and product, selected reference split, and
    different split_group from target. If unavailable, target is skipped;
    there is no same-image fallback.
    """
    reference_split = {
        "train": "train_support",
        "validation": "validation_support",
        "test": "test_support",
        "heldout_brand": "heldout_support",
    }[target_split]
    reference_pool = [r for r in records if r.split == reference_split]
    targets = [r for r in records if r.split == target_split]
    by_brand: dict[str, list[AdRecord]] = defaultdict(list)
    by_product: dict[tuple[str, str], list[AdRecord]] = defaultdict(list)
    for row in reference_pool:
        by_brand[row.brand_id].append(row)
        by_product[(row.brand_id, row.product_id)].append(row)

    triplets: list[ReferenceTriplet] = []
    for target in targets:
        brand_pool = [
            r for r in by_brand[target.brand_id]
            if r.image_path != target.image_path and r.split_group != target.split_group
            and r.product_id != target.product_id
        ]
        product_pool = [
            r for r in by_product[(target.brand_id, target.product_id)]
            if r.image_path != target.image_path and r.split_group != target.split_group
        ]
        if not brand_pool or not product_pool:
            continue
        brand_ref = _stable_rng(seed, target.image_path, "brand").choice(brand_pool)
        product_pool = [r for r in product_pool if r.split_group != brand_ref.split_group]
        if not product_pool:
            continue
        product_ref = _stable_rng(seed, target.image_path, "product").choice(product_pool)
        if brand_ref.image_path == target.image_path or product_ref.image_path == target.image_path:
            raise AssertionError("reference image equals target image")
        if brand_ref.split != reference_split or product_ref.split != reference_split:
            raise AssertionError("reference entered an undeclared conditioning pool")
        triplets.append(ReferenceTriplet(target, brand_ref, product_ref))
    return triplets


@dataclass(frozen=True)
class ReferenceSet:
    target: AdRecord
    brand_references: tuple[AdRecord, ...]
    product_reference: AdRecord


def build_reference_sets(
    records: list[AdRecord],
    target_split: str = "train",
    brand_shots: int = 1,
    seed: int = 2026,
) -> list[ReferenceSet]:
    """Build k product-disjoint support references plus one separate product crop.

    Brand-style references must share the target brand, have distinct product
    IDs (including from the query product), and come from the declared reference
    pool. The product reference is a different image of the exact query product.
    Both reference roles come from the target partition's isolated support pool;
    support images are never targets in train, validation, test, or heldout_brand.
    """
    if brand_shots not in (1, 3, 5):
        raise ValueError("brand_shots must be one of 1, 3, or 5")
    reference_split = {
        "train": "train_support",
        "validation": "validation_support",
        "test": "test_support",
        "heldout_brand": "heldout_support",
    }[target_split]
    pool = [r for r in records if r.split == reference_split]
    targets = [r for r in records if r.split == target_split]
    by_brand: dict[str, list[AdRecord]] = defaultdict(list)
    by_product: dict[tuple[str, str], list[AdRecord]] = defaultdict(list)
    for row in pool:
        by_brand[row.brand_id].append(row)
        by_product[(row.brand_id, row.product_id)].append(row)
    results = []
    for target in targets:
        candidates = [
            r for r in by_brand[target.brand_id]
            if r.product_id != target.product_id
            and r.image_path != target.image_path
            and r.split_group != target.split_group
        ]
        # One image per distinct product, preventing repeated views of one
        # product from masquerading as multiple brand shots.
        by_distinct_product = {}
        for candidate in sorted(candidates, key=lambda x: (x.product_id, x.image_path)):
            by_distinct_product.setdefault(candidate.product_id, []).append(candidate)
        if len(by_distinct_product) < brand_shots:
            continue
        rng = _stable_rng(seed, target.image_path, f"brand-set-{brand_shots}")
        chosen_products = sorted(by_distinct_product)
        rng.shuffle(chosen_products)
        selected = []
        used_groups = {target.split_group}
        for product_id in chosen_products:
            choices = [r for r in by_distinct_product[product_id] if r.split_group not in used_groups]
            if not choices:
                continue
            selected.append(rng.choice(choices))
            used_groups.add(selected[-1].split_group)
            if len(selected) == brand_shots:
                break
        if len(selected) != brand_shots:
            continue
        product_candidates = [
            r for r in by_product[(target.brand_id, target.product_id)]
            if r.image_path != target.image_path and r.split_group not in used_groups
        ]
        if not product_candidates:
            continue
        product_ref = _stable_rng(seed, target.image_path, "product").choice(product_candidates)
        if len({r.product_id for r in selected}) != brand_shots:
            raise AssertionError("brand support product IDs are not unique")
        if any(r.product_id == target.product_id for r in selected):
            raise AssertionError("brand support overlaps query product ID")
        if len({r.split_group for r in selected}) != brand_shots or product_ref.split_group in {r.split_group for r in selected}:
            raise AssertionError("reference split groups are not mutually independent")
        results.append(ReferenceSet(target, tuple(selected), product_ref))
    return results


def write_reference_sets(reference_sets: list[ReferenceSet], output: str | Path) -> None:
    import json
    fields = [
        "target_image", "brand_id", "product_id", "target_split", "target_split_group",
        "brand_reference_images", "brand_reference_brand_ids",
        "brand_reference_product_ids", "brand_reference_splits",
        "brand_reference_split_groups", "product_reference_image",
        "product_reference_brand_id", "product_reference_product_id",
        "product_reference_split", "product_reference_split_group", "scene_prompt",
    ]
    with Path(output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in reference_sets:
            refs = item.brand_references
            writer.writerow({
                "target_image": item.target.image_path,
                "brand_id": item.target.brand_id,
                "product_id": item.target.product_id,
                "target_split": item.target.split,
                "target_split_group": item.target.split_group,
                "brand_reference_images": json.dumps([r.image_path for r in refs]),
                "brand_reference_brand_ids": json.dumps([r.brand_id for r in refs]),
                "brand_reference_product_ids": json.dumps([r.product_id for r in refs]),
                "brand_reference_splits": json.dumps([r.split for r in refs]),
                "brand_reference_split_groups": json.dumps([r.split_group for r in refs]),
                "product_reference_image": item.product_reference.image_path,
                "product_reference_brand_id": item.product_reference.brand_id,
                "product_reference_product_id": item.product_reference.product_id,
                "product_reference_split": item.product_reference.split,
                "product_reference_split_group": item.product_reference.split_group,
                "scene_prompt": item.target.scene_prompt,
            })

def write_triplets(triplets: list[ReferenceTriplet], output: str | Path) -> None:
    fields = [
        "target_image", "brand_id", "product_id", "target_split", "target_split_group",
        "brand_reference_image", "brand_reference_brand_id", "brand_reference_product_id",
        "brand_reference_split", "brand_reference_split_group",
        "product_reference_image", "product_reference_brand_id", "product_reference_product_id",
        "product_reference_split", "product_reference_split_group", "scene_prompt",
    ]
    with Path(output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for t in triplets:
            writer.writerow({
                "target_image": t.target.image_path,
                "brand_id": t.target.brand_id,
                "product_id": t.target.product_id,
                "target_split": t.target.split,
                "target_split_group": t.target.split_group,
                "brand_reference_image": t.brand_reference.image_path,
                "brand_reference_brand_id": t.brand_reference.brand_id,
                "brand_reference_product_id": t.brand_reference.product_id,
                "brand_reference_split": t.brand_reference.split,
                "brand_reference_split_group": t.brand_reference.split_group,
                "product_reference_image": t.product_reference.image_path,
                "product_reference_brand_id": t.product_reference.brand_id,
                "product_reference_product_id": t.product_reference.product_id,
                "product_reference_split": t.product_reference.split,
                "product_reference_split_group": t.product_reference.split_group,
                "scene_prompt": t.target.scene_prompt,
            })
