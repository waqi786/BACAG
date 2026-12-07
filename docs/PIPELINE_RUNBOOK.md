# BACAG reproducible pipeline runbook

## Stage 0 — Environment and provenance
Use Python 3.10/3.11, record CUDA/driver/GPU, package lock, repository commit, model IDs/revisions, and dataset license/provenance. Never run training on a shared login node. Use an approved GPU allocation.

## Stage 1 — Inventory and audit
```bash
python scripts/audit_dataset.py --root "Original Paper Datasets" --output bacag_workspace/data/audit/image_manifest.csv --source-dataset "repository_assets" --license-status unknown
```
The output deliberately leaves brand/product IDs blank. Curate them only from trustworthy provenance. Review exact duplicates and inspect near-duplicates manually or with a documented perceptual-hash threshold. Do not infer brand from folder names.

## Stage 2 — Semantic annotations
Use `schemas/semantic_annotations.schema.json`. Export one JSON object per line to JSONL. Coordinates are normalized xyxy. Classes: product, logo, headline, body_copy, price, call_to_action, background, other. Record annotator and verification status. Independently double-annotate a predeclared subset, calculate agreement, and adjudicate. OCR text is a suggestion, not ground truth.
```bash
python scripts/validate_annotations.py --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --dataset-root "Original Paper Datasets" --report bacag_workspace/data/annotations/validation.json
```

## Stage 3 — Leakage-safe splits
Populate curated CSV columns `image_path,brand_id,product_id,split_group,source_dataset,license_status,annotation_status`. Product identity must be supported by source metadata. Build grouped seen-brand splits or reserve complete held-out brands before fitting:
```bash
# Seen-brand evaluation with product/duplicate groups kept intact
python scripts/build_grouped_splits.py --input bacag_workspace/data/curated_manifest.csv --output bacag_workspace/splits/seen_brand.json --protocol seen_brand_grouped

# Or reserve complete brands before model fitting (replace IDs with curated IDs)
python scripts/build_grouped_splits.py --input bacag_workspace/data/curated_manifest.csv --output bacag_workspace/splits/unseen_brand.json --protocol unseen_brand --heldout-brands BRAND_A,BRAND_B

# For each held-out brand, create product-disjoint 1/3/5-shot support/query partitions
python scripts/build_fewshot_manifest.py --input bacag_workspace/data/heldout_brand_manifest.csv --output bacag_workspace/splits/fewshot.json --shots 1,3,5 --repeats 5 --image-root bacag_workspace/data/raw
```
The grouped split script keeps split_group units intact and checks that a product does not span groups. The few-shot script rejects missing product IDs and guarantees disjoint product IDs between support and query for each brand/repeat. The unseen-brand outer split must be frozen before training, validation, or hyperparameter selection. Fail closed if group IDs are missing.

## Stage 4 — Training and inference
The notebook remains the current model implementation. Run only after stages 0–3 pass and inspect every model's training/inference conditioning parity. Save config, split manifest, code commit, checkpoint hashes, logs, and generated images. Validate gradient flow, optimizer membership, checkpoint resume, single-image inference, batch inference, and OOM/failure handling before long training.

## Stage 5 — Baselines and evaluation
Use identical query images, prompts, product references, image resolution, inference steps, and compute budget. Implement each baseline as a real condition-removal path; do not report a baseline until its outputs exist. Evaluate independent brand/product retrieval, semantic class-wise box metrics, OCR exact match/CER/WER, human pairwise judgments, runtime, memory, and failure rate. Bootstrap at the brand or product-group level, not correlated crops.

## Stage 6 — Paper evidence gate
Every reported number must map to raw predictions, a run config, a split file, a checkpoint, and a metric script. Report mean, SD, 95% CI, sample counts, and failed generations. No single composite score. If the current dataset cannot support an experiment, label it not evaluable and narrow the claim.
