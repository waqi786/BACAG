# Independent-reference BACAG pipeline

## 1. Research validity contract

BACAG has two distinct conditioning channels:
- **Brand-style support:** (k\in\{1,3,5\}) images from the same brand but different product IDs.
- **Product identity:** one separate crop from the same query product, derived from an adjudicated semantic product box.

The product channel must never receive a full reference advertisement. Full ads contain logos, typography, and layout cues that would contaminate the product-identity stream.

The split protocol also isolates support pools by target partition:
- `train_support` for train targets;
- `validation_support` for validation targets;
- `test_support` for test targets;
- `heldout_support` for held-out-brand queries.

Validation/test/held-out support images are never exposed to training as conditioning inputs. Support images are never target images. Product IDs are disjoint across train/validation/test target partitions, and globally unique source/near-duplicate groups never cross partitions.

## 2. Curated manifest and split construction

The human-curated image manifest must contain:

- `image_path`: path relative to the image root;
- `brand_id`: normalized, source-supported brand identity;
- `product_id`: human-verified product identity;
- `split_group`: globally unique source/near-duplicate group.

Do not infer brand or product identity from filenames or DINOv2 similarity. The DINOv2 candidate-pair tool only proposes pairs for human review; two independent reviewers and adjudication are required before product IDs are accepted.

Build the seen-brand target-disjoint split:

```bash
python scripts/build_reference_conditioned_splits.py \
  --input data/curated_manifest.csv \
  --output data/seen_brand_splits.csv \
  --protocol seen_brand --brand-shots 3 \
  --min-train-products 3 --min-query-products 3 --seed 20261208
```

The builder automatically raises the per-partition product minimum to at least (k+1), because each support pool needs (k) distinct other products for every query. With 3-shot support, each seen brand therefore needs at least four products in each of train, validation, and test target partitions. The default three-product statistical minimum is only a capacity gate, not a guarantee of adequate statistical power.

Audit the emitted manifest before building episodes:

```bash
python scripts/audit_dataset_manifest.py \
  --manifest data/seen_brand_splits.csv --image-root data \
  --output reports/dataset_manifest_audit.json
```

## 3. Build reference triplets

All references for a target must come from its matching support pool. Create base triplet manifests:

```bash
python scripts/build_reference_triplets.py --manifest data/seen_brand_splits.csv --image-root data --target-split train --brand-shots 3 --output data/train_3shot.csv --seed 20261208
python scripts/build_reference_triplets.py --manifest data/seen_brand_splits.csv --image-root data --target-split validation --brand-shots 3 --output data/validation_3shot.csv --seed 20261208
python scripts/build_reference_triplets.py --manifest data/seen_brand_splits.csv --image-root data --target-split test --brand-shots 3 --output data/test_3shot.csv --seed 20261208
```

For every query:
- brand references must be from the same target partition's support pool, from (k) distinct products other than the query product;
- product reference must be from the same target partition's support pool and the exact query product;
- target, brand references, and product reference must have distinct source groups.

## 4. Create verified product-reference crops

The semantic annotation JSONL must contain independently adjudicated product regions for every selected product-reference image. The crop builder fails closed if the image or product region is unverified, if there is not exactly one product region, or if the box is invalid.

```bash
python scripts/build_product_reference_crops.py --triplets data/train_3shot.csv --annotations data/semantic_annotations.jsonl --image-root data --output-dir data/derived/product_reference_crops --output-csv data/train_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets data/validation_3shot.csv --annotations data/semantic_annotations.jsonl --image-root data --output-dir data/derived/product_reference_crops --output-csv data/validation_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets data/test_3shot.csv --annotations data/semantic_annotations.jsonl --image-root data --output-dir data/derived/product_reference_crops --output-csv data/test_3shot_with_crops.csv
```

The crop-enriched manifest records crop path, SHA-256, source annotation ID, and normalized/pixel box. Planner training/prediction and renderer loading verify the checksum and reject full-ad product references.

## 5. Train and evaluate the semantic planner

Use the same crop-enriched reference protocol for planner training, validation, and test:

```bash
python scripts/run_planner_seeds.py \
  --train-annotations data/annotations_train.jsonl \
  --val-annotations data/annotations_val.jsonl \
  --train-triplets data/train_3shot_with_crops.csv \
  --val-triplets data/validation_3shot_with_crops.csv \
  --image-root data --dataset-audit reports/dataset_manifest_audit.json \
  --output runs/planner_3shot --seeds 17 42 2026
```

For one fixed seed, planner training can also be run directly with `scripts/train_semantic_layout_planner.py`. The planner receives brand references, the verified same-product crop, OCR/copy condition, and scene prompt. The target advertisement is used as supervision only, never as a conditioning image.

Export test predictions:

```bash
python scripts/predict_semantic_layout.py \
  --annotations data/annotations_test.jsonl \
  --triplets data/test_3shot_with_crops.csv \
  --image-root data \
  --checkpoint runs/planner_3shot/seed_17/best_semantic_layout_planner.pt \
  --output reports/test_3shot_predictions.jsonl
python scripts/evaluate_boxes.py \
  --predictions reports/test_3shot_predictions.jsonl \
  --output reports/test_3shot_metrics.json \
  --bootstrap 2000 --bootstrap-unit brand --seed 2026
```

Choose the bootstrap unit to match the claim: brand clusters for cross-brand claims, product clusters for product-level claims, and image clusters only for image-level claims. Report class-wise metrics and uncertainty.

## 6. Renderer training and independent generation

Set the crop-enriched train and test manifests separately:

```bash
export BACAG_REFERENCE_TRIPLETS_CSV=data/train_3shot_with_crops.csv
export BACAG_EVAL_REFERENCE_TRIPLETS_CSV=data/test_3shot_with_crops.csv
export BACAG_SEMANTIC_LAYOUT_CHECKPOINT=runs/planner_3shot/seed_17/best_semantic_layout_planner.pt
```

Then run renderer seeds only after a one-batch CUDA smoke test passes:

```bash
python scripts/run_renderer_seeds.py \
  --notebook BACAG_End_to_End.ipynb \
  --triplets data/train_3shot_with_crops.csv \
  --eval-triplets data/test_3shot_with_crops.csv \
  --planner-checkpoint runs/planner_3shot/seed_17/best_semantic_layout_planner.pt \
  --dataset-audit reports/dataset_manifest_audit.json \
  --output runs/renderer_3shot --seeds 17 42 2026
```

The renderer notebook enforces target-partition-specific support pools, product crop provenance, separate train/evaluation manifests, and generation only on the evaluation gallery. The smoke test checks finite losses, non-zero gradients, checkpoint reload, and independent-reference inference. CPU CI does not count as a GPU smoke test.

## 7. Held-out-brand evaluation

Held-out brands are excluded from base-model fitting and model selection. Their support images are placed in `heldout_support`; query targets are placed in `heldout_brand`. Base brands use separate `train_support` and `validation_support` pools.

```bash
python scripts/build_reference_conditioned_splits.py \
  --input data/curated_manifest.csv \
  --output data/unseen_brand_splits.csv \
  --protocol unseen_brand --heldout-brands BRAND_A,BRAND_B \
  --brand-shots 3 --min-train-products 3 --min-query-products 3 \
  --seed 20261208
python scripts/build_reference_triplets.py --manifest data/unseen_brand_splits.csv --image-root data --target-split heldout_brand --brand-shots 3 --output data/heldout_3shot.csv --seed 20261208
python scripts/build_product_reference_crops.py --triplets data/heldout_3shot.csv --annotations data/semantic_annotations.jsonl --image-root data --output-dir data/derived/product_reference_crops --output-csv data/heldout_3shot_with_crops.csv
```

This tests generalization to unseen brands and products when an explicit same-product reference is supplied. It does not test generation without product references.

## 8. Annotation and claim discipline

- Every image record and every semantic region used for training must be independently verified/adjudicated.
- The current planner supports one region per semantic class. Multi-instance product/logo/text advertisements must be excluded or handled by a future set-prediction model.
- Target-derived OCR text is an oracle-copy condition unless independently supplied as campaign brief copy.
- Human-curated scene prompts must be authored without inspecting the target layout; otherwise label them as oracle scene conditions.
- The renderer currently has no deterministic exact-text compositor or separate text-fidelity loss. OCR is an evaluation diagnostic, not a training objective.
- Global CLIP similarity is diagnostic only; product-gallery retrieval, region-level evaluation, OCR audit, and blinded human evaluation are still required.

## 9. Current execution status

The split builder, support sampler, crop builder, planner/renderer data loaders, notebook contracts, and tests are implemented. The full MAdVerse DINOv2 identity-candidate workflow is being run separately. No crop-enriched gold manifest, planner GPU run, renderer GPU smoke test, multi-seed generation experiment, external baseline comparison, or final quantitative BACAG result is claimed yet.
