# BACAG reference-conditioned split contract

## Why a dedicated split builder is required

BACAG uses two different reference roles that must never be conflated:

1. **Brand-style support:** same brand, different product IDs from the query.
2. **Product-identity reference:** same product ID as the query, but a different image and source/near-duplicate group.

Therefore, the indivisible leakage unit is the globally unique source/near-duplicate `split_group`, not the product identity. The same group ID must not cross partitions even if duplicate copies are assigned different brand labels. Product IDs are intentionally allowed to span partitions only for the explicitly declared same-product reference channel. The brand-style references remain product-disjoint from each query.

The legacy `scripts/build_grouped_splits.py` requires every product to belong to exactly one split group. That rule is incompatible with the same-product reference channel and can make validation/test triplets impossible. Use `scripts/build_reference_conditioned_splits.py` for the active BACAG protocol.

## Seen-brand reference-conditioned protocol

Each product receives one globally unique support source group in the support pool corresponding to its target partition: `train_support`, `validation_support`, or `test_support`. These pools are mutually isolated. A validation/test support image is never used as a training reference, and support images are never target images. All remaining source groups for that product are assigned to exactly one target partition: `train`, `validation`, or `test`. Product IDs therefore do not cross target partitions.

For each target partition, the corresponding support pool must contain at least (k+1) distinct products so every query can receive (k) other-product brand references. The builder therefore enforces at least (max(3,k+1)) target products in each of `train`, `validation`, and `test` by default. Each partition's support pool is populated only by products assigned to that partition.

The target partition's own support pool supplies both reference roles: (k) brand-style images from distinct products other than the query product, and one crop from the same query product. This prevents validation/test reference images from appearing in training as conditioning inputs. Thus support images are never target images, and the same-product reference is not an image that the model has previously optimized as a target.

Products with only one source group are assigned to exactly one partition-specific support pool and cannot be target queries. The (max(3,k+1)) minimum is only a basic episode-capacity gate, not enough by itself for narrow confidence intervals or strong statistical power; report actual independent product counts.

```bash
python scripts/build_reference_conditioned_splits.py \
  --input bacag_workspace/data/curated_manifest.csv \
  --output bacag_workspace/splits/seen_brand_reference_conditioned.csv \
  --protocol seen_brand --brand-shots 3 --min-train-products 3 \
  --min-query-products 3 --seed 20261208
```

Create reference manifests for each target partition. All reference roles are drawn from the support-only pool:

```bash
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split train --brand-shots 3 --output bacag_workspace/references/train_3shot.csv --seed 20261208
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split validation --brand-shots 3 --output bacag_workspace/references/validation_3shot.csv --seed 20261208
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split test --brand-shots 3 --output bacag_workspace/references/test_3shot.csv --seed 20261208
```

Before planner/renderer training, enrich every reference manifest with a verified product-region crop. The product-reference stream must not receive the full reference advertisement, because that would leak logo, typography, and layout cues into the product-identity channel:

```bash
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/train_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/train_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/validation_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/validation_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/test_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/test_3shot_with_crops.csv
```

The crop builder fails closed unless the support image has exactly one independently verified/adjudicated product region. It stores the crop checksum and annotation ID in the manifest. Planner training/prediction and renderer loading verify this provenance and checksum.

The planner is trained on `train_3shot_with_crops.csv`, selected on `validation_3shot_with_crops.csv`, and evaluated once on `test_3shot_with_crops.csv`. Renderer training uses the crop-enriched training manifest; generation/evaluation uses the separate crop-enriched test manifest. Never reuse training targets as the generation gallery.
## Held-out-brand few-shot protocol

Held-out brands are excluded from base-model fitting and model selection. For each held-out product, one source group is assigned to `heldout_support` and the remaining source groups are assigned to `heldout_brand` query. Products with only one source group may serve as support but cannot be query products.

The `heldout_support` pool supplies both reference roles and must contain at least (k+1) distinct products:
- (k) brand-style images from (k) distinct products other than the query product;
- one separate, adjudicated product-region crop from the query's same product.

Support images are conditioning inputs only. They never enter gradient training or validation/model selection. The base brands use product-disjoint train/validation target partitions and separate `train_support` and `validation_support` pools, each with at least (k+1) products.

```bash
python scripts/build_reference_conditioned_splits.py \
  --input bacag_workspace/data/curated_manifest.csv \
  --output bacag_workspace/splits/unseen_brand_reference_conditioned.csv \
  --protocol unseen_brand --heldout-brands BRAND_A,BRAND_B \
  --brand-shots 3 --min-train-products 3 --min-query-products 3 --seed 20261208
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/unseen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split heldout_brand --brand-shots 3 --output bacag_workspace/references/heldout_3shot.csv --seed 20261208
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/heldout_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/heldout_3shot_with_crops.csv
```

Report held-out-brand results separately from seen-brand results. This protocol tests generalization to held-out brands and products when a separate same-product reference is supplied; it does not test generation without product references.
## Renderer train/evaluation separation

The notebook requires two different environment variables; both manifests must be crop-enriched and draw references only from the support pool matching their target split:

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
