# MAdVerse identity-review guide

## What the review queue means

The current workflow verifies the 1,947 archive images and computes DINOv2 nearest-neighbour candidates within the source leaf-label group. The review queue uses cosine similarity >= 0.95 to prioritize a smaller set for manual inspection. This threshold is only a workload-prioritization rule; it is not a probability, a calibrated confidence, or proof of same-product identity.

The previous unrestricted top-10 run produced 11,270 unique candidate pairs. Filtering that frozen candidate list at cosine similarity >= 0.95 yields 263 priority pairs. Its artifact is retained on GitHub Actions run 48015638362 for audit. The updated workflow reruns the extraction with this threshold to emit a directly validated smaller queue. These 263 pairs are review priorities only and must still be adjudicated manually.

## Required independent decisions

Each pair must be inspected by two independent reviewers. Use exactly one decision:
- `same_product`: both images depict the same exact product/model/variant. Provide the evidence source and assign a stable `normalized_brand_id` and `same_product_id`.
- `different_product`: same brand/category may be present, but the exact product identity differs. Provide evidence and a normalized brand ID; do not assign a shared product ID.
- `same_campaign_different_product`: the creatives appear related to the same campaign or near-duplicate design, but the product differs. Provide a campaign/near-duplicate group ID and evidence; do not assign a shared product ID.
- `uncertain`: insufficient visual/provenance evidence. Do not assign identity IDs.

Reviewer IDs must differ. If reviewers disagree, an adjudicator must record the final decision and ID. Never resolve disagreement by automatically accepting the higher DINO score.

## Evidence standard

- Compare product shape, model/variant details, packaging, model numbers, visible identifiers, and reliable source/provenance records.
- Similar background, typography, campaign styling, category, or brand logo is not sufficient to claim same product.
- Different camera angles may show the same product, but require discriminative evidence.
- Do not infer product identity from filename suffixes or DINO score.
- Keep exact duplicate groups and campaign/near-duplicate groups distinct from product identity.
- Record uncertainty rather than guessing.

## Validation and downstream use

After two reviewers complete the CSV, run:

```bash
python scripts/validate_product_identity_reviews.py \
  --input product_identity_candidates.csv \
  --output product_identity_review_validation.json
```

Only adjudicated, validated decisions may be reconciled into the image-level identity manifest. Product-disjoint split construction must run only after product IDs and source/campaign groups have been reviewed. The MAdVerse metadata hierarchy is not a substitute for normalized brand/product identities.

## Current status

- Archive integrity: 1,947/1,947 metadata paths matched and decoded in the archive audit.
- Exact byte duplicates: seven duplicate pairs (1,940 unique SHA-256 contents).
- Identity candidates: 11,270 in the unrestricted proposal run; 263 exceed the operational DINOv2 similarity threshold of 0.95 and are included in the downloadable priority review queue.
- Human reviews, adjudicated product IDs, and product-disjoint benchmark splits: not yet completed.
- Source image rights must be reviewed separately; archive integrity does not grant redistribution rights.
