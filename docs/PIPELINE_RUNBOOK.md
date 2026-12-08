> For an end-to-end run on a GPU machine, start with [RUN_ON_GPU.md](RUN_ON_GPU.md) and `python scripts/run_pipeline.py`.

# BACAG reproducible pipeline runbook

## Stage 0 — Environment and provenance
Use Python 3.10/3.11, record CUDA/driver/GPU, package lock, repository commit, model IDs/revisions, and dataset license/provenance. Never run training on a shared login node. Use an approved GPU allocation.

## Stage 1 — Inventory and audit
```bash
python scripts/audit_dataset.py --root "bacag_workspace/data/images" --output bacag_workspace/data/audit/image_manifest.csv --source-dataset "repository_assets" --license-status unknown
```
The output deliberately leaves brand/product IDs blank. Curate them only from trustworthy provenance. Review exact duplicates and inspect near-duplicates manually or with a documented perceptual-hash threshold. Do not infer brand from folder names.

## Stage 2 — Semantic annotations
Use `schemas/semantic_annotations.schema.json`. Export one JSON object per line to JSONL. Coordinates are normalized xyxy. Classes: product, logo, headline, body_copy, price, call_to_action, background, other. Record annotator and verification status. Independently double-annotate a predeclared subset, calculate agreement, and adjudicate. OCR text is a suggestion, not ground truth.
```bash
python scripts/validate_annotations.py --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --dataset-root "bacag_workspace/data/images" --report bacag_workspace/data/annotations/validation.json
```

## Stage 3 — Leakage-safe reference-conditioned splits

Populate curated CSV columns `image_path,brand_id,product_id,split_group`. Product identity and source/near-duplicate group must be independently verified. In BACAG's reference-conditioned task, each product receives one support-only source group in the matching partition-specific pool (`train_support`, `validation_support`, `test_support`, or `heldout_support`). All remaining source groups for that product are assigned to exactly one target partition, so product IDs are disjoint across train/validation/test targets. Each partition uses only its own support pool for same-product crops and k brand-style references; validation/test support is never exposed during training.

Use the dedicated builder rather than the legacy generic grouped splitter:
```bash
# Seen brands: one support-only group per product; remaining groups are product-disjoint across train/validation/test
python scripts/build_reference_conditioned_splits.py --input bacag_workspace/data/curated_manifest.csv --output bacag_workspace/splits/seen_brand.csv --protocol seen_brand --brand-shots 3 --min-train-products 3 --min-query-products 3 --seed 20261208

# Held-out brands: support and query source groups are explicitly separated
python scripts/build_reference_conditioned_splits.py --input bacag_workspace/data/curated_manifest.csv --output bacag_workspace/splits/unseen_brand.csv --protocol unseen_brand --heldout-brands BRAND_A,BRAND_B --brand-shots 3 --min-train-products 3 --min-query-products 3 --seed 20261208
```
The builder emits an eligibility summary and fails closed when a brand lacks enough distinct products or a query product lacks enough independent source groups. It does not invent product identities. See [REFERENCE_SPLIT_CONTRACT.md](REFERENCE_SPLIT_CONTRACT.md).

Create base triplet manifests first, then enrich each with verified product crops. The crop-enriched files are the only manifests accepted by planner training/prediction and renderer training/inference:
```bash
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand.csv --image-root bacag_workspace/data/raw --target-split train --brand-shots 3 --output bacag_workspace/references/train_3shot.csv
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand.csv --image-root bacag_workspace/data/raw --target-split validation --brand-shots 3 --output bacag_workspace/references/validation_3shot.csv
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand.csv --image-root bacag_workspace/data/raw --target-split test --brand-shots 3 --output bacag_workspace/references/test_3shot.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/train_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/train_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/validation_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/validation_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/test_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/test_3shot_with_crops.csv
```

For held-out-brand evaluation, generate `heldout_brand` targets whose references come only from `support`. Support images are conditioning inputs only and must never enter gradient training or model selection. The same-product reference channel means this is not product-unseen generalization; state that distinction explicitly.

## Stage 4 — Training and inference
The notebook requires separate crop-enriched `BACAG_REFERENCE_TRIPLETS_CSV` (training) and `BACAG_EVAL_REFERENCE_TRIPLETS_CSV` (validation/test) manifests, plus a verified semantic planner checkpoint. The triplets must use `train_support` for training and the matching validation/test support pool for evaluation. Full reference ads are not allowed in the product-identity stream; use only adjudicated product-region crops. The renderer gallery is generated only from the evaluation manifest. Run only after stages 0–3 pass and inspect every model's training/inference conditioning parity. Save config, split manifest, code commit, checkpoint hashes, logs, and generated images. Validate gradient flow, optimizer membership, checkpoint resume, single-image inference, batch inference, and OOM/failure handling before long training.

## Stage 5 — Baselines and evaluation
Use identical query images, prompts, product references, image resolution, inference steps, and compute budget. Implement each baseline as a real condition-removal path; do not report a baseline until its outputs exist. Evaluate independent brand/product retrieval, semantic class-wise box metrics, OCR exact match/CER/WER, human pairwise judgments, runtime, memory, and failure rate. Bootstrap at the brand or product-group level, not correlated crops.

## Stage 6 — Paper evidence gate
Every reported number must map to raw predictions, a run config, a split file, a checkpoint, and a metric script. Report mean, SD, 95% CI, sample counts, and failed generations. No single composite score. If the current dataset cannot support an experiment, label it not evaluable and narrow the claim.
