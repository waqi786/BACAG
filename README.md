# BACAG: Brand-Aware Controllable Advertising Generation

BACAG is a research prototype for controllable advertisement composition using separate brand-style references, product-identity references, semantic layout constraints, text, and diffusion-based rendering.

**Research status:** the engineering pipeline is under active reconstruction. The repository contains source/design assets and an annotation pilot, but it does not yet contain a sufficiently curated, independently verified dataset or confirmatory GPU results. The presence of training and evaluation scripts is not evidence that experiments have been run.

## Research design

For each query advertisement, BACAG keeps two reference roles separate:

- **Brand-style support:** 1, 3, or 5 images from distinct products of the same brand/style, excluding the query product.
- **Product reference:** one separate image of the exact query product, from a different image and source group.

The semantic planner predicts one box and one presence score for each of seven classes: product, logo, headline, body copy, price, call to action, and background. A class is treated as absent only when it is explicitly listed in `complete_classes`; unreviewed classes are masked from presence loss and evaluation.

The renderer combines scene/text conditioning, brand support, product identity, and semantic layout. The query image is a supervision target, not an input to the planner.

## Advanced research and prototype package

The expanded target methodology, research questions, formal task, data governance, losses, baselines, evaluation dashboard, statistical plan, and evidence gates are documented in [ADVANCED_RESEARCH_PACKAGE.md](docs/ADVANCED_RESEARCH_PACKAGE.md).

Editable methodology figures:
- [End-to-end BACAG architecture](figures/bacag_architecture.mmd)
- [Dataset, split, and evaluation protocol](figures/bacag_data_and_evaluation.mmd)
- [Interactive prototype workflow](figures/bacag_prototype_flow.mmd)
- [Paper figure captions and placement guide](paper/FIGURE_CAPTIONS.md)

The interactive creative-workspace requirements and acceptance criteria are in [PROTOTYPE_PRODUCT_SPEC.md](docs/PROTOTYPE_PRODUCT_SPEC.md).

**Important:** these documents describe the stronger target method. The deterministic typography/logo compositor, complete spatially controlled renderer, full prototype, and confirmatory performance results must not be described as completed until their code and experiments are verified.

## Repository map

- `BACAG_End_to_End.ipynb` — end-to-end renderer and generation implementation.
- `bacag/` — reference sampling, semantic annotation reader/model, and renderer contracts.
- `bacag/compositor.py` — deterministic product/logo and exact-copy composition stage (tested independently of diffusion rendering).
- `bacag/evaluation.py` — reusable OCR text, retrieval, box-geometry, and layout-constraint metrics.
- `scripts/run_compositor.py` — executable local campaign composition pipeline from a JSON project manifest.
- `bacag/local_app.py` — local-only browser studio for composing and previewing creatives without a cloud service.
- `scripts/evaluate_creatives.py` — converts frozen OCR and identity-retrieval predictions into paired, per-query metric records.
- `scripts/extract_generated_region_crops.py` — extracts predicted product/logo crops from generated outputs.
- `scripts/evaluate_layout_constraints.py` — exports per-query safe-margin, overlap, missing-region, and text-overflow metrics.
- `scripts/build_identity_retrieval_predictions.py` — ranks generated brand/product crops against human-verified identity galleries using a frozen DINOv2 evaluator.
- `configs/confirmatory_experiments.json` — machine-readable pre-registration template for aggregation, channel, layout, text, external-baseline, and human-study experiments.
- `scripts/` — dataset audit, split/reference manifest construction, training, prediction, evaluation, and multi-seed orchestration.
- `schemas/semantic_annotations.schema.json` — semantic annotation contract.
- `docs/` — dataset audit, experimental protocol, independent-reference design, and runbook.
- `paper/` — manuscript draft, evidence ledger, figure captions, and bibliography (`paper/references.bib`).

## Environment

Use Python 3.10 or 3.11. Install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

GPU training requires a compatible CUDA/PyTorch environment and an approved GPU allocation. Do not launch long jobs on a shared login node. Record the repository commit, CUDA/driver, GPU model, package versions, model revisions, seeds, and dataset hashes for every run.

## Reproducible workflow

### 1. Inventory source images

```bash
python scripts/audit_dataset.py --root "bacag_workspace/data/images" --output bacag_workspace/data/audit/image_manifest.csv --source-dataset repository_assets --license-status unknown
```

The audit does not infer brand or product identity. Curate these fields from trustworthy provenance, document licenses, inspect near-duplicates, and record exclusions.

### 2. Curate and validate semantic annotations

Create JSONL annotations using `schemas/semantic_annotations.schema.json`. Each record needs image metadata, top-level verification, region boxes in normalized xyxy coordinates, and explicit `complete_classes` for classes reviewed as present or absent.

```bash
python scripts/validate_annotations.py --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --dataset-root "bacag_workspace/data/images" --report bacag_workspace/data/annotations/validation.json
```

OCR output and generic layout boxes are not semantic ground truth. Independently double-annotate a predeclared subset and adjudicate disagreements.

### 3. Freeze leakage-safe splits and references

Build a curated CSV with `image_path,brand_id,product_id,split_group`; the split builder creates the `split` column. Do not guess product or brand IDs from filenames or folder names.

```bash
python scripts/build_reference_conditioned_splits.py --input bacag_workspace/data/curated_manifest.csv --output bacag_workspace/splits/seen_brand_reference_conditioned.csv --protocol seen_brand --brand-shots 3 --min-train-products 3 --min-query-products 3
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split train --brand-shots 3 --output bacag_workspace/references/train_3shot.csv
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split validation --brand-shots 3 --output bacag_workspace/references/validation_3shot.csv
python scripts/build_reference_triplets.py --manifest bacag_workspace/splits/seen_brand_reference_conditioned.csv --image-root bacag_workspace/data/raw --target-split test --brand-shots 3 --output bacag_workspace/references/test_3shot.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/train_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/train_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/validation_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/validation_3shot_with_crops.csv
python scripts/build_product_reference_crops.py --triplets bacag_workspace/references/test_3shot.csv --annotations bacag_workspace/data/annotations/semantic_annotations.jsonl --image-root bacag_workspace/data/raw --output-dir bacag_workspace/data/raw/derived/product_reference_crops --output-csv bacag_workspace/references/test_3shot_with_crops.csv
```

The dedicated split builder preserves global source/near-duplicate groups and product-disjoint target partitions. Each target partition has its own isolated support pool (`train_support`, `validation_support`, `test_support`); held-out brands use `heldout_support`. Each pool provides brand-style references from other products and a same-product crop. Validation/test support images are never exposed during training, and support images are never targets. Use separate train and evaluation manifests; do not reuse training targets in the generation gallery. See [the reference split contract](docs/REFERENCE_SPLIT_CONTRACT.md) for seen-brand and held-out-brand commands and eligibility rules.

### 4. Train and evaluate

Train the semantic planner only after verified annotations and reference manifests exist:

```bash
python scripts/train_semantic_layout_planner.py --train-annotations bacag_workspace/data/annotations/train.jsonl --val-annotations bacag_workspace/data/annotations/validation.jsonl --train-triplets bacag_workspace/references/train_1shot.csv --val-triplets bacag_workspace/references/validation_1shot.csv --image-root "bacag_workspace/data/images" --output bacag_workspace/checkpoints/planner_seed17 --seed 17
```

Then export predictions and compute class-wise precision, recall, F1, IoU, and image-cluster bootstrap confidence intervals:

```bash
python scripts/predict_semantic_layout.py --annotations bacag_workspace/data/annotations/test.jsonl --triplets bacag_workspace/references/test_1shot.csv --image-root "bacag_workspace/data/images" --checkpoint bacag_workspace/checkpoints/planner_seed17/best_semantic_layout_planner.pt --output bacag_workspace/predictions/test_1shot.jsonl
python scripts/evaluate_boxes.py --predictions bacag_workspace/predictions/test_1shot.jsonl --output bacag_workspace/metrics/test_1shot.json --bootstrap 2000 --bootstrap-unit brand
```

The renderer notebook requires `BACAG_SEMANTIC_LAYOUT_CHECKPOINT`, crop-enriched `BACAG_REFERENCE_TRIPLETS_CSV` for training, and a separate crop-enriched `BACAG_EVAL_REFERENCE_TRIPLETS_CSV` for validation/test generation. Product references must be crops from adjudicated semantic product boxes, not full reference advertisements. Its gated smoke test is enabled with `BACAG_RUN_RENDERER_SMOKE_TEST=1`. Use `scripts/run_planner_seeds.py` and `scripts/run_renderer_seeds.py` only after a single-seed smoke test passes and both manifests are frozen.

See the [reviewer-risk register](docs/REVIEWER_RISK_REGISTER.md) for likely objections and evidence gates. See [the HPC execution templates](hpc/README.md) for approved single-GPU planner/renderer seed runs. See [docs/ADVANCED_EXPERIMENT_MATRIX.md](docs/ADVANCED_EXPERIMENT_MATRIX.md) for the full baseline/ablation/statistical matrix, [docs/PIPELINE_RUNBOOK.md](docs/PIPELINE_RUNBOOK.md) for the executable workflow, and [paper/RESULTS_STATUS.md](paper/RESULTS_STATUS.md) for the evidence ledger.

## Launch the local browser studio

Start the local-only creative studio from the repository root:

```bash
python -m bacag.local_app --root . --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765`, place your licensed images in `assets/`, and enter their relative paths, layout regions, and exact copy. The app writes a PNG and JSON report under `outputs/local_app/`. The image preview and JSON report are served locally. It binds to loopback by default and rejects asset paths that escape the repository root. This is a functional local composition UI, not yet the complete drag-and-drop campaign editor or diffusion inference interface.

## Run the deterministic prototype

A portable example project is provided at `configs/example_campaign.json`. Put your own background, product cutout, approved logo, and licensed font at the referenced paths (or edit the paths), then run:

```bash
python scripts/run_compositor.py --project configs/example_campaign.json
```

The command writes `creative.png` and `composition_report.json`, including input/output SHA-256 hashes, copy fields, text overflow, safe-margin and protected-overlap warnings. Add `--strict` to return a non-zero exit code when validation warnings remain. This is the deterministic composition prototype; it does not run diffusion or establish brand/product fidelity by itself.

To evaluate generated-image OCR and frozen identity-retrieval predictions, prepare JSONL as documented in `scripts/evaluate_creatives.py` and run:

```bash
python scripts/evaluate_creatives.py --predictions predictions.jsonl --output-jsonl artifacts/metrics/per_query.jsonl --summary artifacts/metrics/summary.json
python scripts/compare_paired_metrics.py --input artifacts/metrics/per_query.jsonl --baseline prompt_only --candidate BACAG --lower-is-better headline_text_cer headline_text_wer body_copy_text_cer body_copy_text_wer price_text_cer price_text_wer call_to_action_text_cer call_to_action_text_wer --output artifacts/metrics/paired_comparison.json
```

Use the exact same held-out query IDs and the correct independent `cluster_id` for every method. OCR hypotheses must come from the same frozen OCR engine/version for all methods. See `docs/METRICS_EVALUATION_STANDARD.md` before interpreting any result.

## Dataset discovery and claim limitations

The verified Git-tree inventory and external dataset acquisition strategy are documented in [docs/DATASET_DISCOVERY_2026-12-08.md](docs/DATASET_DISCOVERY_2026-12-08.md). The current tracked assets are 43 PinkVector and 51 VintageRed PNG files (94 files, 93 unique contents after one exact duplicate). The 28 MAdVerse-derived annotation records reference source images that are not stored in the repository; their corresponding official Advert Gallery archive members have been checksum-verified and decoded in an ephemeral workflow.


### MAdVerse pilot audit and recovery

The legacy 28-record pilot has a reproducible audit in [docs/MADVERSE_PILOT_AUDIT.md](docs/MADVERSE_PILOT_AUDIT.md). The full archive's DINOv2 identity-candidate workflow and two-reviewer adjudication rules are described in [docs/MADVERSE_IDENTITY_REVIEW_GUIDE.md](docs/MADVERSE_IDENTITY_REVIEW_GUIDE.md). The official Zenodo web and Advert Gallery annotation metadata have been downloaded with checksum verification. All 28 legacy pilot filenames match exactly one Advert Gallery metadata row, and all 28 leaf labels match the legacy brand-group keys. The 28/28 pilot source images have since passed byte-level archive verification (SHA-256, dimensions, successful decode). Product IDs remain unavailable, so this does not establish product-disjoint episodes or semantic ground truth.

- Regenerate the legacy pilot audit: `python scripts/audit_madverse_pilot.py`
- Acquire official metadata: `python scripts/acquire_madverse_metadata.py`
- Reconcile metadata: `python scripts/audit_madverse_metadata.py --web-metadata ... --adgal-metadata ...`
- Re-run byte-level verification or optionally extract only the 28 pilot images locally: `python scripts/verify_madverse_pilot_images.py --archive ... --adgal-metadata ... --extract-dir ...`

The [metadata acquisition workflow](https://github.com/waqi786/BACAG/actions/workflows/acquire-madverse-metadata.yml) uploads metadata and a pilot mapping report. The [image verification workflow](https://github.com/waqi786/BACAG/actions/workflows/verify-madverse-pilot-images.yml) downloads the 925.8 MB archive ephemerally and uploads only image dimensions and SHA-256 verification manifests—never the source images or archive.
## Current dataset and claim limitations

The repository snapshot contains 43 PinkVector files and 51 VintageRed files (94 tracked files, 93 unique byte contents after one exact duplicate), plus a MAdVerse-derived annotation file with generic layout/OCR records. These are not 93 verified semantic advertisements. Stable product IDs, semantic region classes, verified absence labels, and complete provenance are not established by the existing annotations.

Accordingly, do not claim semantic-layout accuracy, product-disjoint generalization, unseen-brand few-shot performance, or improved generation quality until the corresponding curated data, baselines, GPU runs, predictions, and statistical analyses are complete. Historical notebook numbers are exploratory only.

## License

The code repository is licensed under the terms in [LICENSE](LICENSE). Dataset and model assets may have separate terms; verify their provenance and licenses independently before redistribution or publication.


## Dataset governance and acquisition

The canonical dataset workflow and research governance documents are maintained on `main`:

- [Dataset source registry](docs/DATASET_SOURCES.md)
- [Full MAdVerse Advert Gallery audit](docs/MADVERSE_FULL_ARCHIVE_AUDIT.md)
- [MAdVerse taxonomy review queue builder](scripts/build_madverse_taxonomy_review.py)
- [MAdVerse few-shot capacity audit](scripts/audit_madverse_fewshot_capacity.py)
- [MAdVerse image identity review sheet](scripts/build_madverse_identity_review.py)
- [DINOv2-assisted product identity review proposals](scripts/propose_product_identity_pairs.py)
- [Two-reviewer product identity adjudication validator](scripts/validate_product_identity_reviews.py)
- [Verified product-reference crop builder](scripts/build_product_reference_crops.py)
- [Semantic annotation guidelines](docs/ANNOTATION_GUIDELINES.md)
- [Independent annotation review schema](schemas/annotation_review.schema.json)
- [Inter-annotator agreement validator](scripts/validate_annotation_reviews.py)
- [Research blueprint](docs/RESEARCH_BLUEPRINT.md)
- [Implementation gap audit](docs/IMPLEMENTATION_GAP_AUDIT.md)
- [Machine-readable source registry](configs/dataset_sources.yaml)
- [Bounded public dataset acquisition](scripts/download_public_datasets.py)
- [Manifest integrity validator](scripts/validate_manifest.py)
- [Brand-disjoint split builder](scripts/make_brand_disjoint_splits.py)
- [Reviewer stress test and publication evidence gates](docs/REVIEWER_STRESS_TEST.md)
- [Reference-conditioned split contract](docs/REFERENCE_SPLIT_CONTRACT.md)
- [Research code audit and publication blockers](docs/RESEARCH_CODE_AUDIT_2026-12-08.md)


Tracked PinkVector/VintageRed images and MAdVerse pilot metadata are candidate research assets, not automatically verified benchmark data. Check source provenance, licensing, duplicate groups, brand/product identity, and semantic annotations before using them for training or evaluation. Third-party raw images must not be redistributed unless their applicable terms permit it.
