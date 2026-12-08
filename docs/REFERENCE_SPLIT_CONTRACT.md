# BACAG reference-conditioned split contract

## Why a dedicated split builder is required

BACAG uses two different reference roles that must never be conflated:

1. **Brand-style support:** same brand, different product IDs from the query.
2. **Product-identity reference:** same product ID as the query, but a different image and source/near-duplicate group.

Therefore, the indivisible leakage unit is the globally unique source/near-duplicate `split_group`, not the product identity. The same group ID must not cross partitions even if duplicate copies are assigned different brand labels. Product IDs are intentionally allowed to span partitions only for the explicitly declared same-product reference channel. The brand-style references remain product-disjoint from each query.

The legacy `scripts/build_grouped_splits.py` requires every product to belong to exactly one split group. That rule is incompatible with the same-product reference channel and can make validation/test triplets impossible. Use `scripts/build_reference_conditioned_splits.py` for the active BACAG protocol.

## Seen-brand reference-conditioned protocol

For every product that is eligible for query evaluation, the builder requires at least four independently verified source groups:
- two groups in `train`, so training targets and validation/test targets can each receive a separate same-product reference;
- one group in `validation`;
- one group in `test`.

Additional source groups are assigned to `train`. Products with insufficient groups remain available as training/style-reference material but are excluded from validation/test queries. The report lists every exclusion.

Each brand must have at least (k+1) distinct product IDs for (k)-shot brand-style support and, by default, at least three eligible query products. The three-query minimum is only a basic episode-capacity gate, not enough by itself for narrow confidence intervals or strong statistical power; report actual independent query counts.

```bash
python scripts/build_reference_conditioned_splits.py \
  --input bacag_workspace/data/curated_manifest.csv \
  --output bacag_workspace/splits/seen_brand_reference_conditioned.csv \
  --protocol seen_brand --brand-shots 3 --seed 20261208
```

Then build fixed manifests for every stage:

```bash
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split train --brand-shots 3 --output bacag_workspace/references/train_3shot.csv --seed 20261208
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split validation --brand-shots 3 --output bacag_workspace/references/validation_3shot.csv --seed 20261208
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split test --brand-shots 3 --output bacag_workspace/references/test_3shot.csv --seed 20261208
```

Before renderer training, enrich every reference manifest with a verified product-region crop. The product-reference stream must not receive the full reference advertisement, because that would leak logo, typography, and layout cues into the product-identity channel:

```bash
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/train_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/train_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/validation_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/validation_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/test_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/test_3shot_with_crops.csv
```

The crop builder fails closed unless the product reference image has exactly one independently verified/adjudicated product region. It stores the crop checksum and annotation ID in the manifest. The renderer notebook rejects manifests without these fields or with a crop checksum mismatch.

The planner is trained on `train_3shot_with_crops.csv`, selected on `validation_3shot_with_crops.csv`, and evaluated once on `test_3shot_with_crops.csv`. Renderer training uses the crop-enriched training manifest; generation/evaluation uses a separate crop-enriched validation/test manifest. Never reuse training targets as the generation gallery.

## Held-out-brand few-shot protocol

Held-out brands are excluded from base-model training and model selection. For each held-out product with at least two independent source groups, the builder assigns one group to `support` and the remaining groups to `heldout_brand` query. Products with only one group may serve as support but cannot be query products with an independent same-product reference.

A held-out brand must have at least (k+1) distinct support product IDs and at least one product with both a support view and an independent query view. A product with only one source group can still contribute a brand-style support image, but cannot be a query product. The support pool supplies:
- (k) brand-style images from (k) distinct products other than the query product;
- one separate image of the query's same product.

Base brands receive train/validation partitions and remain the only brands used for gradient training and model selection.

```bash
python scripts/build_reference_conditioned_splits.py \
  --input bacag_workspace/data/curated_manifest.csv \
  --output bacag_workspace/splits/unseen_brand_reference_conditioned.csv \
  --protocol unseen_brand --heldout-brands BRAND_A,BRAND_B \
  --brand-shots 3 --seed 20261208
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/unseen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split heldout_brand --brand-shots 3 --output bacag_workspace/references/heldout_3shot.csv --seed 20261208
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/heldout_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/heldout_3shot_with_crops.csv
```

Support images are conditioning inputs only. They must never enter gradient training or validation/model selection. Report held-out-brand results separately from seen-brand results.

## Renderer train/evaluation separation

The notebook requires two different environment variables:

```bash
export BACAG_REFERENCE_TRIPLETS_CSV=bacag_workspace/references/train_3shot_with_crops.csv
export BACAG_EVAL_REFERENCE_TRIPLETS_CSV=bacag_workspace/references/test_3shot_with_crops.csv
export BACAG_SEMANTIC_LAYOUT_CHECKPOINT=bacag_workspace/checkpoints/planner_seed17/best_semantic_layout_planner.pt
```

The renderer runner hashes both manifests and reuses them unchanged across seeds:

```bash
python scripts/run_renderer_seeds.py \
  --notebook BACAG_End_to_End.ipynb \
  --triplets bacag_workspace/references/train_3shot_with_crops.csv \
  --eval-triplets bacag_workspace/references/test_3shot_with_crops.csv \
  --planner-checkpoint bacag_workspace/checkpoints/planner_seed17/best_semantic_layout_planner.pt \
  --output bacag_workspace/experiments/renderer_3shot --seeds 17 42 2026
```

For held-out-brand evaluation, set the evaluation variable to the held-out-brand manifest. The notebook rejects evaluation manifests containing training targets.

## Interpretation boundary

This is a **reference-conditioned product identity** setting: the query receives a separate same-product image. It is not product-unseen generalization. The brand-style support set is product-disjoint, but the complete input set is not product-identity-disjoint. A separate no-product-reference/product-disjoint experiment is required for claims about generating unseen products.
