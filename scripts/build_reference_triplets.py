#!/usr/bin/env python3
"""Build train-only independent brand/product reference triplets."""
import argparse
from bacag.reference_sampling import build_reference_triplets, load_ad_manifest, write_triplets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Curated CSV with image_path, brand_id, product_id, split, split_group")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-split", default="train", choices=["train", "validation", "test", "heldout_brand"])
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    records = load_ad_manifest(args.manifest, args.image_root)
    triplets = build_reference_triplets(records, args.target_split, args.seed)
    if not triplets:
        raise SystemExit("No valid independent reference triplets; add verified multi-view product and brand reference images.")
    write_triplets(triplets, args.output)
    print(f"Wrote {len(triplets)} independent triplets to {args.output}")
    print("Reference pool: support for heldout_brand queries; train for all base-brand validation/test queries.")
if __name__ == "__main__":
    main()
