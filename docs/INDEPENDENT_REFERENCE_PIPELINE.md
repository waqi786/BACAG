# Independent-reference renderer experiment

## Why this change exists

The previous renderer path used the target advertisement as its own brand and
product reference. That is reconstruction/self-conditioning, not independent
reference-conditioned generation. The research branch now disables that
training path and requires a curated triplet CSV through
`BACAG_REFERENCE_TRIPLETS_CSV`.

## Required curated image manifest

Create a CSV with these columns:

- `image_path`: path relative to dataset root
- `brand_id`: normalized source-supported brand identity
- `product_id`: human-verified product identity
- `split`: one of train, validation, test, heldout_brand
- `split_group`: near-duplicate/source group; one group cannot cross splits

Do not infer `brand_id` or `product_id` from filenames. A human/source audit
must establish identity. Product images must be distinct views/files; duplicate
views or crops of the same source image do not count as independent references.

## Build triplets

From the repository root:

```bash
python scripts/build_reference_triplets.py \
  --manifest data/curated_manifest.csv \
  --image-root data \
  --target-split train \
  --output data/train_triplets.csv \
  --seed 2026
```

Set the environment variable before running the notebook:

```bash
export BACAG_REFERENCE_TRIPLETS_CSV=data/train_triplets.csv
```

The triplet builder chooses a different same-brand training image for brand
conditioning and a different same-brand/same-product training image for
product conditioning. It skips targets with no independent product view.
For validation/test targets, both references are selected from the training
partition. It never falls back to the target image itself.

This protocol intentionally exposes a support product reference for a query
of that same product. Report it as reference-conditioned product identity
evaluation, not as a product-unseen generalization test. The separate
brand-few-shot support/query protocol remains governed by
`docs/EXPERIMENT_PROTOCOL.md`.

## Notebook behavior

The renderer notebook now:
- requires `BACAG_REFERENCE_TRIPLETS_CSV` and fails closed if absent;
- trains on distinct target, brand-reference, and product-reference images;
- computes product identity against the independent product reference;
- computes brand consistency against the independent brand reference;
- uses the independent product reference for IP-Adapter;
- exposes `GenerationRunner.generate_one` for explicit independent references;
- saves a final checkpoint after training and supports bounded one-batch smoke
  execution with checkpoint reload and independent-reference inference.

The old target-as-own-reference dataset remains only as a diagnostic object;
it is not used as the renderer training dataloader or generation gallery.

## Annotation agreement

Two annotators should independently annotate the same sampled images using
the schema in `docs/EXPERIMENT_PROTOCOL.md`. Validate each file first, then
run:

```bash
python scripts/audit_annotation_agreement.py \
  --annotator-a data/annotations_a.jsonl \
  --annotator-b data/annotations_b.jsonl \
  --output reports/annotation_agreement.json
```

The report includes per-class matched IoU, unmatched regions, and exact text
agreement among matched regions. It uses greedy IoU matching, so describe this
matching procedure and adjudication process in the paper. Agreement does not
replace adjudication: unresolved disagreements must be reviewed and corrected
by an adjudicator before annotations are marked verified.

## GPU smoke test and full runs

After the curated manifest and verified annotations are ready, run the notebook
from a clean kernel on an authorized GPU. Call
`run_renderer_engineering_smoke(...)` with one batch from the independent
reference dataloader and one explicit target/brand-reference/product-reference
triple. The function checks finite one-batch loss, ControlNet checkpoint
presence, loading into a fresh optimizer, and an output image from independent
reference inference.

The smoke function is implemented but has not been run in this repository
session. A successful CPU CI test is not evidence of SDXL/ControlNet GPU
execution. Full multi-seed experiments must use frozen manifests, checkpoints,
raw predictions, and predeclared metrics.


## Verified semantic layout planner training

The old four-slot CGL proxy planner is no longer accepted by the renderer
notebook. Train the seven-class planner using adjudicated JSONL annotations
and independent-reference triplets:

```bash
python scripts/build_reference_triplets.py --manifest data/curated_manifest.csv --image-root data --target-split train --output data/train_triplets.csv
python scripts/build_reference_triplets.py --manifest data/curated_manifest.csv --image-root data --target-split validation --output data/val_triplets.csv
python scripts/train_semantic_layout_planner.py \
  --train-annotations data/annotations_train.jsonl \
  --val-annotations data/annotations_val.jsonl \
  --train-triplets data/train_triplets.csv \
  --val-triplets data/val_triplets.csv \
  --image-root data --output runs/layout_seed_2026 --seed 2026
```

The planner predicts one box for each of the seven schema classes. It receives
brand-reference, product-reference, OCR/text-content and human-curated scene-prompt
embeddings. The target advertisement image is used only as the supervised renderer
target / annotation source, never as a planner conditioning input. This removes
target-image leakage and makes planner training consistent with generation-time
conditioning. The dataset
reader rejects unverified annotations and multiple boxes of the same class;
extend the model's query representation if multi-instance classes are needed.
The training script jointly fits the planner and four CLIP feature adapters,
then saves all five modules in one checkpoint. The notebook loads those exact
adapter weights into its brand/product/scene/text encoders, preserving feature
parity between planner training and renderer training/inference.

Set `BACAG_SEMANTIC_LAYOUT_CHECKPOINT` to the resulting
`best_semantic_layout_planner.pt` before running the renderer notebook.
Use separate seeds/output directories for multi-seed planner experiments.
The planner script is implemented but has not been run on a GPU in this
session; no layout IoU result is claimed.


## Held-out-brand few-shot protocol (important distinction)

For base-brand validation/test queries, reference images are drawn only from
`train`. For a genuinely unseen brand, this is impossible by definition:
the model has no training images for that identity. Such queries therefore use
a separately curated `support` split containing the explicitly supplied
few-shot brand/product references. These support images are conditioning inputs
only; they must never enter gradient-based training or model selection.

Example manifest rows for a held-out brand use:
- `support`: few-shot references supplied at evaluation time;
- `heldout_brand`: target queries, with distinct image paths and split groups.

Generate those triplets with:
```bash
python scripts/build_reference_triplets.py --manifest data/curated_manifest.csv --image-root data --target-split heldout_brand --output data/heldout_triplets.csv --seed 2026
```

Before generating any triplets, run:
```bash
python scripts/audit_dataset_manifest.py --manifest data/curated_manifest.csv --image-root data --output reports/dataset_manifest_audit.json
```

The audit checks missing files, exact duplicate image hashes, split-group
leakage, and held-out brand contamination. It separately reports same-product
overlap across train/evaluation because reference-conditioned product identity
may intentionally require a product view. That overlap must not be described as
product-disjoint evaluation. Report the exact product-disjoint protocol
separately, with disjoint support/query product IDs and a clearly stated
conditioning task. Do not conflate image-disjoint reference conditioning with
product-identity-disjoint evaluation.

### Two distinct reference roles

The sampler enforces two different roles for each target:
- **Brand-style reference:** same brand, different product ID, different image,
  and different split group. This prevents the brand-style reference from
  leaking the query product identity.
- **Product reference:** same brand and same product ID, but a different image
  and split group. This is a separate query-specific conditioning input, not
  one of the brand-style few-shot support examples.

Consequently, report two axes separately: product-disjoint brand support, and
same-product reference-image conditioning. Do not describe the complete input
set as product-identity-disjoint because the product-reference side channel
intentionally shares the query product ID.
