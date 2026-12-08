#!/usr/bin/env python3
"""Build leakage-aware reference manifests (legacy triplets or k-shot sets)."""
import argparse
from bacag.reference_sampling import (
    build_reference_triplets, load_ad_manifest, write_triplets,
    build_reference_sets, write_reference_sets,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-split", default="train",
                        choices=["train", "validation", "test", "heldout_brand"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--brand-shots", type=int, choices=[1, 3, 5], default=None,
                        help="Write a k-shot reference-set manifest; omit for legacy single-reference triplets.")
    args = parser.parse_args()
    records = load_ad_manifest(args.manifest, args.image_root)
    if args.brand_shots is None:
        triplets = build_reference_triplets(records, args.target_split, args.seed)
        if not triplets:
            raise SystemExit("No valid independent reference triplets.")
        write_triplets(triplets, args.output)
        count = len(triplets)
        mode = "legacy triplets"
    else:
        sets = build_reference_sets(records, args.target_split, args.brand_shots, args.seed)
        if not sets:
            raise SystemExit("No valid reference sets; each target needs k distinct other products and a separate same-product view.")
        write_reference_sets(sets, args.output)
        count = len(sets)
        mode = f"{args.brand_shots}-shot reference sets"
    print(f"Wrote {count} {mode} to {args.output}")
    print("Brand references are product-disjoint from the query; product reference is a separate same-product side channel.")
    print("Reference pool: isolated by target split (train_support/validation_support/test_support/heldout_support); evaluation support is never exposed during training.")

if __name__ == "__main__":
    main()
