# BACAG research-code audit — 8 December 2026

**Scope:** repository-level review of the active split builder, reference sampler, semantic planner, evaluation scripts, renderer notebook, CI workflow, and paper evidence ledger.

**Important boundary:** this is an engineering/research-validity audit, not evidence of model performance. No new GPU training result is created by these changes.

## 1. Critical issues found and addressed

| Area | Issue found | Change made | Remaining evidence required |
|---|---|---|---|
| Notebook training path | Legacy four-slot planner/random image split and ablation cells could run before the new seven-class renderer path, mixing incompatible targets and invalid metrics. | Disabled legacy cells 20–24 and 32–36. The active notebook requires the verified seven-class planner checkpoint. | Execute a clean notebook on an authorized GPU. |
| Train/test separation | Renderer generation gallery reused the renderer training dataset. | Added mandatory `BACAG_EVAL_REFERENCE_TRIPLETS_CSV`; generation gallery now uses a separate validation/test/held-out-brand dataset. | Verify frozen train/eval manifests and inspect generated test outputs. |
| Split feasibility | Legacy grouped splitter required each product to remain in one split group, conflicting with the same-product reference channel. | Added `scripts/build_reference_conditioned_splits.py` with explicit source-group partitions, product-reference capacity checks, held-out support/query assignment, and exclusion report. | Run on human-verified product IDs and inspect all emitted episodes. |
| Box geometry | Planner could emit invalid normalized rectangles with (x+w>1) or (y+h>1). | Changed box decoding to constrained center/size parameterization; added geometry and gradient tests. | Measure on adjudicated semantic annotations. |
| Statistical uncertainty | Layout evaluator supported image-cluster bootstrap only. | Added image-, brand-, and product-cluster bootstrap, cluster IDs in predictions, and macro class summaries. | Use brand bootstrap for cross-brand claims and product/source-group bootstrap for product claims. |
| Product-reference contamination | The product-reference stream received a full reference advertisement, allowing logo, typography, and layout cues to leak into the product-identity channel. | Added `scripts/build_product_reference_crops.py`; planner training/prediction and renderer training/inference now require a checksum-verified crop from exactly one adjudicated product region. | Create enough adjudicated product boxes; current one-box rule excludes multi-instance ads. |
| Generation identity diagnostics | Generation evaluator used trainable identity adapters that were optimized by the same objectives. | Switched its global-similarity diagnostic to the frozen pretrained CLIP backbone rather than the trainable adapters. | Replace global similarity with independent product-crop/brand-region retrieval and blinded human checks. |
| External comparisons | Notebook cloned external baseline repositories without actually running comparable inference. | Disabled clone-only baseline cell; baselines are explicitly deferred until official weights, licenses, and matched test execution are available. | Execute official implementations on identical query items. |
| Legacy paper outputs | Old summary/export cells depended on random-split proxy metrics and could create misleading paper tables. | Disabled those cells. The evidence ledger remains the only source for paper-eligible numbers. | Populate only from archived confirmatory runs. |

## 2. Validation completed

The following GitHub Actions run passed on commit `c8b4360cc72e0ed904b02f1cd7719bbc6059b4a1`:

- Python compilation for `scripts/` and `bacag/`;
- notebook syntax and research-contract validation;
- complete unit-test suite;
- tracked image inventory audit;
- legacy MAdVerse pilot metadata audit.

Run: https://github.com/waqi786/BACAG/actions/runs/48000303793

The later regression run on commit `6e91f1e273e21d177836509436213b2e7c41c8b0` also passed, including the region-verification and global cross-brand source-group checks: https://github.com/waqi786/BACAG/actions/runs/48000851133

This is CPU/CI engineering validation. It does **not** run SDXL/ControlNet, train the semantic planner on real data, execute the renderer smoke test, or establish any generation-quality metric. Later commits must also pass CI before their changes are considered validated.

## 3. Dataset status and hard limitations

- The MAdVerse Advert Gallery source audit reports 1,947 metadata/image entries, 1,940 unique byte contents, and seven exact duplicate pairs. This is source integrity, not a semantic benchmark.
- MAdVerse's hierarchy labels are not verified corporate brand IDs or product IDs. Stable within-brand product identity remains a manual/provenance task.
- The 28-record legacy pilot is not sufficient for confirmatory training or broad generalization. Its historical generic layout/OCR annotations are not seven-class semantic ground truth.
- PinkVector/VintageRed repository assets are candidate source images, not automatically verified brand/product-labeled benchmark examples.
- Dataset-specific image rights and redistribution permissions must be checked independently of the code repository's MIT license.

No product-disjoint few-shot episode should be claimed until stable product IDs and independent source groups have been reviewed.

## 4. Remaining reviewer-critical risks

### 4.1 Input-condition provenance

The planner uses text/copy and a human-curated scene prompt as input conditions. The current pipeline does not yet prove that scene prompts were authored independently of the target advertisement. If a prompt is reverse-engineered after viewing the target, it can leak target layout/content. Likewise, OCR text extracted from the target is an oracle copy condition, not proof that a user-provided brief can be handled.

Required action:
- store `required_copy` and `scene_prompt` as explicit condition fields;
- record their provenance and authoring time;
- ensure test conditions are prepared without using target layout or visual appearance;
- label target-derived copy as an oracle-copy setting if retained.

### 4.2 Multi-instance semantic layout

The current planner supports one box per semantic class and rejects multiple boxes of the same class. Real advertisements may contain multiple product packs, several text lines, multiple logos, or repeated price/CTA regions.

Required action: move to a variable-size set/DETR-style region representation or explicitly narrow the task to one canonical region per class and report excluded cases. Do not silently drop extra instances.

### 4.3 Generation evaluation

Frozen global CLIP similarity is a diagnostic only. It can be dominated by background and does not establish exact product identity, logo correctness, layout fidelity, or text fidelity.

Required action:
- product-gallery Recall@1/mAP with hard negatives and product crops/masks;
- brand-gallery Recall@1/mAP with brand/logo regions where available;
- semantic class-wise layout IoU/presence F1 on generated images, using a separately validated evaluator;
- OCR exact-string/CER/WER with audited OCR failures;
- blinded, randomized human pairwise evaluation;
- report failures and all denominators.

### 4.4 Renderer conditioning and optimization

The notebook uses SDXL + depth ControlNet with a rasterized semantic box map and a separate product reference/IP-Adapter path. The exact semantic map's utility and all objective gradients must be established empirically. A non-zero gradient smoke check is necessary but not sufficient.

Required action: GPU smoke test, fresh-process checkpoint reload, fixed-seed inference, intervention tests for brand/product/layout/copy, and multi-seed renderer training.

### 4.5 Baseline fairness and novelty

PosterMaker, MS-Diffusion, EasyRef, and IP-Adapter are comparison candidates, not reproduced baselines yet. Their task inputs differ; only methods that can be run fairly on the same test queries and budget should enter the main table. A combination of known components is not automatically a novel algorithm.

Required action: complete a closest-work comparison and isolate the scientific contribution through controlled ablations and intervention tests.

## 5. Paper-eligibility gate

A result may enter the abstract/main table only when all of the following are archived:

1. licensed/provenance-reviewed dataset version;
2. independently reviewed brand/product/source-group manifest;
3. frozen train/validation/test or held-out-brand split hashes;
4. verified semantic annotations and adjudication record;
5. input brief/copy provenance;
6. model commit, exact pretrained revisions, config, and seed;
7. successful GPU run logs and checkpoint hash;
8. raw per-query predictions and generated images;
9. evaluator version, hard-negative gallery, and metric script;
10. cluster-bootstrap intervals, paired tests, and failure/exclusion logs.

The old exploratory values (including the historical layout IoU 0.0932 and brand-embedding similarity 0.9561) remain excluded from confirmatory claims because they came from a tiny random image split and invalid evaluation construction.

## 6. Current verdict

**Engineering validity is improving; scientific performance remains unproven.** The split and evaluation architecture is now more coherent, but the data identities, independent prompts, semantic labels, GPU runs, fair baselines, and human evaluation remain decisive blockers.

The right next milestone is not a larger training sweep. It is a verified dataset manifest with enough source groups/products per brand to pass the new split-capacity checks, followed by adjudicated annotations and one end-to-end GPU smoke run.
