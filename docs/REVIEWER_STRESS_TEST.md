# BACAG reviewer stress test and publication gate

**Status:** protocol/design document; no experimental result is implied by this file.
**Purpose:** anticipate major reviewer objections before confirmatory runs and make every central claim traceable to evidence.

## 1. Positioning: what is the paper actually claiming?

BACAG should be positioned as a controlled study of *disentangled few-shot conditioning for advertisement generation*, not as a generic image generator and not as a claim that a diffusion model can independently solve every design task.

The core distinction to test is the separation of:
1. brand-style support images from distinct products;
2. a separate same-product reference image;
3. structured semantic layout constraints;
4. exact copy and optional logo assets.

The target advertisement is never an input to the planner or inference path. It is used only as a training target and as the source for human-verified supervision.

**Primary claim (conditional on evidence):** separating brand-style and product-identity evidence, while explicitly conditioning generation on semantic layout and copy, improves the controllability of generated advertisements under a leakage-safe evaluation protocol.

Do not claim superiority until the full model beats strong, correctly implemented baselines on predeclared primary outcomes.

## 2. Reviewer objection matrix

| Reviewer question / likely objection | Evidence required before submission | Failure response |
|---|---|---|
| Is the task novel, or just IP-Adapter + layout + text? | A precise closest-work comparison; component-level distinction; controlled baselines; explain what is learned versus inherited from frozen models. | Narrow novelty to the demonstrated conditioning protocol or methodological contribution; do not claim a new diffusion paradigm. |
| Does brand support leak the query product? | Product IDs and source groups; brand references sampled from distinct products; query product excluded from style support; manifest assertions. | Mark affected episodes invalid and rebuild manifests. |
| Is product identity genuinely preserved? | Separate same-product reference; independent product-gallery retrieval with hard negatives; crop/mask-level analysis; blinded product-match audit. | Report product preservation as unresolved; do not substitute whole-image CLIP similarity. |
| Does the method generalize to unseen brands? | Brand-disjoint outer split frozen before training/tuning; support-only images for held-out brands; brand-clustered CIs; per-brand results. | Limit claims to seen-brand held-out-product evaluation. |
| Is layout semantic or merely saliency alignment? | Human-verified class boxes/presence labels; class-wise IoU and presence F1; adjudicated evaluation subset; oracle-layout diagnostic. | Call outputs layout proposals, not semantic layout control. |
| Does layout actually control the renderer? | Intervention test: alter one box while holding all other inputs/seed fixed; spatial adherence should change in the intended region. Confirm training/inference parity. | Remove the layout-control claim until the renderer consumes spatial conditions. |
| Is text really correct? | Exact target strings; OCR exact-match, CER/WER by field; human verification of OCR failures; specify whether text is generated or composited. | Distinguish text placement from exact typography; report limitations honestly. |
| Are the baselines fair? | Same queries, references where supported, prompts, resolution, sampling steps, seeds and evaluation; official code/checkpoints and configuration hashes. | Label unavailable methods explicitly; never compare incompatible paper-reported numbers as reproduced results. |
| Are improvements statistically reliable? | At least three training seeds; repeated support resamples; paired test inputs; brand/product-group bootstrap; effect sizes, CIs and Holm correction. | Report uncertainty and exploratory status; do not claim significance. |
| Is the dataset large/representative enough? | Counts by brand/product/source group/category/language; coverage and missingness; license/provenance; split-level tables. | Narrow scope and claims; do not inflate the number of images into independent products or brands. |
| Are annotations reliable? | Annotation guide; two independent annotators on a predeclared subset; class-wise agreement; adjudication; verified absence labels. | Mask unknown classes and exclude unverified labels from gold evaluation. |
| Are results reproducible? | Dataset/split/reference hashes, commit, model revisions, configs, seeds, raw outputs, logs, checkpoints and metric code. | Result is not paper-eligible until artifact set is complete. |
| Is human preference biased? | Blinded randomized pairwise study, balanced order, fixed rubric, rater count, agreement and analysis plan. | Avoid human-preference claims; retain objective metrics only. |
| Does the system merely memorize templates? | Template/source-group-disjoint tests, nearest-neighbor retrieval audit, duplicate/near-duplicate checks, diversity and memorization analysis. | Restrict claims and report memorization failures. |
| What is the cost/latency? | Hardware, peak VRAM, median/p95 latency, preprocessing, number of steps, trainable parameters and failure rate. | State resource requirements; do not imply practical deployment. |
| Are the images legally usable? | Dataset-specific terms, underlying-image rights, provenance and redistribution decisions. | Keep images private, exclude them, or use only permitted metadata/features. |

## 3. Mandatory experiments in priority order

### Gate A — dataset validity (must pass first)
- Resolve source provenance and image rights for every candidate source.
- Verify image bytes and SHA-256; identify exact and near-duplicate groups.
- Curate brand IDs, product IDs, source-image IDs and split groups from evidence, not filenames.
- Recover the MAdVerse pilot images and manually verify the 28 image-to-metadata mappings.
- Annotate semantic classes: product, logo, headline, body copy, price, CTA, background.
- Mark a class absent only after explicit review; unknown is not negative.
- Double-annotate a fixed subset and adjudicate.
- Publish eligible counts and exclusions before training.

**Stop condition:** no product-disjoint few-shot experiment if product identity cannot be verified. No unseen-brand claim if complete held-out brands cannot be reserved.

### Gate B — planner validity
- Compare class-frequency/geometric priors, prompt-only, brand-only, brand+product, and full planner.
- Report class-wise presence precision/recall/F1, IoU, center/size error and macro averages.
- Report both image-cluster and brand-cluster uncertainty where appropriate.
- Compare predicted layout with oracle layout only as an upper-bound diagnostic.
- Test calibration of presence confidence and report selective performance if confidence is used.

### Gate C — renderer validity
- Confirm the renderer consumes the exact predicted layout at train and inference time.
- Confirm brand and product references remain separate conditioning streams.
- Verify gradients for each claimed objective reach intended trainable parameters.
- Confirm optimizer includes every intended trainable parameter and excludes frozen parameters.
- Save/reload checkpoint and reproduce fixed-seed output.
- Run a single-batch GPU smoke test before any long run.
- Run intervention tests for brand reference, product reference, layout box and copy changes.

### Gate D — confirmatory comparisons
Minimum internal comparisons:
- prompt-only;
- product-only;
- brand-only (1/3/5);
- brand + product with simple mean aggregation;
- brand + product + layout;
- full BACAG;
- full BACAG with oracle layout;
- separate brand, product, layout, copy and objective ablations.

External comparisons should prioritize official, executable methods with compatible inputs: IP-Adapter, PosterMaker, EasyRef, and MS-Diffusion where the task and implementation genuinely match. State explicitly when a method is not directly comparable. Do not create a straw-man implementation.

### Gate E — statistical and human evaluation
- Freeze primary endpoints and analysis before test runs.
- Use identical query items and paired seeds across methods.
- Use at least three training seeds and repeated few-shot support resamples.
- Bootstrap at the independent brand level for unseen-brand claims and at product/source-group level for product claims.
- Report mean, SD, 95% CI, effect size, exact p-value and corrected p-value.
- Include failed generations in denominators and classify failure modes.
- Human evaluation must be blinded, randomized and rubric-based; report agreement.

## 4. Primary endpoints (avoid a misleading single score)

| Claim | Primary endpoint | Required diagnostic |
|---|---|---|
| Brand fidelity | Brand-gallery Recall@1 / mAP on held-out brands | Per-brand scores; logo/brand-region crop; hard negatives |
| Product preservation | Product-gallery Recall@1 on held-out product queries | Product crop/mask; identity failure grid |
| Layout control | Macro class-wise IoU plus presence F1 | Per-class support, oracle gap, box intervention |
| Copy fidelity | Exact-string rate | CER/WER per field; OCR error audit |
| Visual quality | Blinded pairwise preference | Rater agreement and quality failure taxonomy |
| Diversity | Pairwise LPIPS or frozen-feature diversity | Duplicate/memorization audit |
| Efficiency | Median and p95 latency, peak VRAM | Hardware, precision, steps, failure rate |

Do not average these into one composite headline score unless the weighting is justified and pre-registered. A gain in visual similarity must not conceal worse text or product identity.

## 5. Required stress tests

1. **Reference permutation:** shuffle the order of brand support images; output should be stable for a permutation-invariant aggregator.
2. **Reference count:** evaluate exactly 1, 3 and 5 style references; support images must represent distinct products.
3. **Wrong-brand intervention:** replace brand support while holding product, prompt, layout and seed fixed; brand-specific features should change while product identity remains stable.
4. **Wrong-product intervention:** replace product reference while holding brand support fixed; product should change while brand style remains stable.
5. **Layout intervention:** move/resize one region; generated region placement should respond locally and predictably.
6. **Copy intervention:** change only headline or CTA; exact rendered text should change without unrelated identity drift.
7. **Support contamination:** deliberately include the query product in brand support as a positive-control leakage test; quantify how much apparent performance is inflated.
8. **Near-duplicate stress test:** evaluate after perceptual near-duplicate grouping and strict source-group exclusion.
9. **Hard-negative retrieval:** include visually similar products and brands from the same category.
10. **Robustness:** test aspect-ratio changes, low-resolution references, partial occlusion, missing optional logo, long copy and multilingual text only where supported by verified data.
11. **Failure analysis:** report malformed layouts, missing elements, product substitution, logo hallucination, illegible text, overlaid regions and generation failures.
12. **Memorization audit:** nearest-neighbor search against training images and human inspection of suspiciously similar outputs.

## 6. Claim-to-artifact ledger

Every reported result must have a row in a machine-readable ledger with:
- claim ID and exact manuscript sentence;
- dataset version and license status;
- frozen split/reference manifest hashes;
- code commit and environment;
- model/checkpoint hashes;
- seed and support-resample ID;
- raw generated images and predictions;
- metric implementation/version and raw per-example scores;
- statistical script, bootstrap seed and confidence interval;
- exclusions and failure records;
- reviewer-facing figure/table generated from the archived outputs.

A number without this lineage is exploratory and must not enter the abstract or main results table.

## 7. Paper narrative and contribution discipline

A defensible contribution structure, if supported by evidence:
1. A task formulation that separates brand-style support from same-product identity evidence.
2. A conditioning architecture that keeps those evidence channels distinct and integrates explicit semantic layout and structured copy.
3. A leakage-aware few-shot evaluation protocol with product-disjoint support and held-out-brand testing.
4. A multi-dimensional evaluation of brand fidelity, product preservation, layout, text, quality and efficiency.

The protocol/dataset contribution may be valuable even if the full generator does not outperform every baseline. Do not overstate an engineering integration as algorithmic novelty.

## 8. Award-oriented quality bar (not a guarantee)

A prize-worthy submission typically needs a clear problem with broad relevance, a genuinely new and well-isolated insight, strong evidence across meaningful settings, excellent figures and writing, reproducibility, and a compelling demonstration. More modules or larger tables do not automatically create impact.

Before submission, an independent reviewer should be able to:
- reproduce the primary table from released artifacts;
- identify exactly what each reference image contributes;
- verify that no test target leaked into conditioning or model selection;
- see both successes and failures;
- understand why the proposed method is different from the closest prior work;
- inspect a visually compelling but honestly representative qualitative panel.

## 9. Current status

This document is a reviewer-oriented experimental plan. It does not change the status of the existing pilot or convert engineering tests into model results. The 28-image/seven-brand MAdVerse pilot is not sufficient for confirmatory unseen-brand/product-disjoint claims without verified product identities and expanded eligible data. No performance claim should be upgraded until the relevant GPU runs and artifact-backed analysis are complete.
