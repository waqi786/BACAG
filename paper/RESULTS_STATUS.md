# Paper evidence ledger

This file prevents exploratory notebook outputs from being mistaken for confirmatory results.

## Current evidence status

The repository's saved notebook output reports:
- 400 CGL layout samples extracted.
- Layout pretraining resumed and ran to step 1,200.
- Main encoder/layout training used 22 training and 6 held-out examples.
- Saved held-out layout IoU: 0.0932 (SD 0.0679).
- Saved held-out brand-embedding similarity: 0.9561 (SD 0.0264).
- A saved paired Wilcoxon comparison reports p=0.0625.

These are historical notebook outputs, not independently reproduced results. They must not be described as final performance because the current experimental design has unresolved validity issues: very small test set, random image-level split, brand-centroid construction that includes registry images outside the test fold, non-semantic layout targets, invalid ablation aggregation, and a renderer loading failure on the recorded CPU environment.

## Confirmatory results table

Populate only from fresh runs with archived predictions and configs.

| Experiment | Dataset version | Split ID | Seed(s) | Metric | Result | 95% CI | Artifact |
|---|---|---|---|---|---:|---|---|
| Prompt-only | pending | pending | pending | pending | pending | pending | pending |
| Product reference | pending | pending | pending | pending | pending | pending | pending |
| Brand reference | pending | pending | pending | pending | pending | pending | pending |
| Brand + product | pending | pending | pending | pending | pending | pending | pending |
| Layout only | pending | pending | pending | pending | pending | pending | pending |
| Full BACAG | pending | pending | pending | pending | pending | pending | pending |

## Publication gate

A complete empirical paper is not ready until:
1. Dataset provenance and licenses are documented.
2. Semantic annotations are independently checked.
3. Leakage-safe splits are frozen and released.
4. Renderer conditioning and gradient flow are verified.
5. Every baseline is executed on the same test set.
6. Raw per-example predictions and generated images are archived.
7. Statistical intervals are computed at the independent unit.
8. Human evaluation is completed if claims include perceived quality or preference.

Do not fill pending cells with estimates, expected values, or synthetic numbers.


## Engineering status (2026-12-07)

The `research-rebuild-v2` branch now includes:
- strict independent brand/product reference triplet generation and identity/split checks;
- a renderer notebook dataset that fails closed if independent reference triplets are not supplied;
- a seven-class semantic layout planner, verified-annotation dataset reader, and CUDA training script;
- a notebook checkpoint contract that loads the planner and its exact four feature-adapter weights;
- independent-reference renderer losses and an explicit one-batch/checkpoint-reload/inference smoke-test function;
- annotation agreement and unit-test tooling.

These are implementation artifacts, not experimental results. GitHub Actions CPU CI validates Python compilation, notebook syntax, and unit tests. It does not load SDXL/ControlNet, run a GPU batch, validate real annotations, or establish image quality.

The renderer training path now requires both:
- `BACAG_SEMANTIC_LAYOUT_CHECKPOINT`: a checkpoint trained on adjudicated semantic annotations;
- `BACAG_REFERENCE_TRIPLETS_CSV`: a curated target/brand-reference/product-reference manifest.

Neither a verified real-data semantic checkpoint nor a successful GPU renderer smoke run has been produced in this work session. The full GPU experiment and all numerical performance claims therefore remain pending.


## Follow-up evaluation hardening

The reference protocol now distinguishes base-brand and genuinely unseen-brand
evaluation. Base-brand validation/test references come from the training split;
unseen-brand targets use a separately declared `support` split. Support images
are few-shot conditioning inputs only and are not gradient-training data.

A manifest audit script now reports missing files, exact duplicate hashes,
split-group leakage, held-out-brand contamination, and same-product overlap
between training and evaluation. Same-product overlap is reported separately
because it may be intentionally required for product-reference conditioning;
it must not be mislabeled as product-disjoint evaluation.

The semantic planner conditioning contract was tightened to use four independent
inputs: brand reference, product reference, OCR/text content, and a human-curated
scene prompt. The target advertisement is no longer a planner input. This
addresses target-image leakage and aligns planner training with inference.
Every planner training triplet must therefore contain a non-empty
`scene_prompt`.

These changes are code/protocol improvements. They have not produced new
GPU metrics. The latest CI runs before this final target-free conditioning
patch passed; CI must be rerun on the current head before treating the patch as
validated.


## Latest engineering checkpoint (current branch head)

- Held-out-brand queries now use an explicit `support` reference pool; base-brand
  validation/test queries use `train` references.
- Brand-style reference images are selected from a different product ID than
  the query. The separate product-reference image intentionally matches the
  query product ID but is a different image and split group.
- The semantic planner and renderer use human-curated scene-prompt embeddings,
  not the target advertisement image, as scene conditioning. The target image
  remains only a supervised renderer target and annotation source.
- Notebook static validation now checks the target-free conditioning contract.
- The paper task formulation and protocol text were updated to describe these
  distinct reference roles and avoid calling the entire input set
  product-identity-disjoint.

Validation caveat: a previous CI run passed 24 tests on commit
`e0c5bbc`, before the target-free conditioning and latest protocol edits.
A subsequent push-triggered run on commit `beba842` ended in
`startup_failure` without creating a test job. The current head
`abd83a7` has not yet received a successful CI run. Do not claim the latest
patches are CI-verified until a fresh run passes. No GPU training, renderer
smoke test, or quantitative result has been produced.


## Multi-shot, presence-metric, and reproducibility engineering (2026-12-08)

Implemented on `research-rebuild-v2`:
- k-shot reference-set builder for exactly 1, 3, or 5 brand-style images;
- brand-style references must be from distinct product IDs and exclude the query product;
- the same-product product-reference image is written to separate columns and remains a separate encoder/conditioning path;
- renderer dataset, training loop, and dataset inference aggregate brand references per query, never across batch examples;
- semantic planner now has a class-presence head alongside box regression;
- annotation reader distinguishes positive boxes, explicitly reviewed absent classes
  (`complete_classes`), and unknown/unreviewed classes;
- planner training uses masked presence BCE and logs validation presence accuracy,
  precision, and recall;
- prediction export and image-cluster bootstrap evaluation report class-wise
  precision, recall, F1, IoU, center error, and percentile 95% intervals;
- renderer smoke function now independently audits finite, non-zero gradients
  from diffusion, product-identity, and brand-identity objectives;
- renderer checkpoint files are atomically written and include model, optimizer,
  seed, and Python/NumPy/PyTorch/CUDA RNG state;
- planner and renderer multi-seed orchestration scripts reuse fixed input
  manifests, record SHA-256 hashes, and isolate outputs per seed.

Important validation boundary:
- The new code has not yet passed a successful current-head CI run; recent
  GitHub Actions runs have reported startup failures before test execution.
- No real GPU smoke test, checkpoint reload test, inference run, or multi-seed
  training has been executed in this session.
- The class-presence evaluator is only statistically valid where annotation
  records explicitly mark reviewed absences via `complete_classes`. Unknown
  classes are masked and must not be treated as negatives.
- The 1/3/5-shot architecture is implemented but still needs real-data tests to
  verify image loading, memory use, gradient paths, and end-to-end output quality.

No new quantitative result is claimed. The next empirical gate is a fresh CI
pass, then a single authorized-GPU smoke run with a verified k-shot manifest
and semantic planner checkpoint, followed by the predeclared seed runs.


The k-shot implementation now includes exact per-query pooling, distinct source
groups across all references, a class-presence head with explicit unknown-label
masking, prediction export, image-cluster bootstrap intervals, and fixed-split
seed runners. Renderer checkpoint schema v3 stores epoch/batch cursor and RNG
states; the deterministic sampler can resume from the recorded batch position.
A gated notebook smoke path independently checks all three renderer objectives
and performs a fresh-optimizer reload plus independent-reference inference.
Current-head CI and GPU execution remain required before these paths can be
called validated.


## CI checkpoint

GitHub Actions passed on commit `b88d32d`: notebook static validation
reported 35 code cells, and 32 unit tests passed. That successful run includes
the full-history whitespace check and Python compilation. It predates the
subsequent exact-resume, extra RNG verification, and final evaluator hardening
commits. A fresh run on the current branch head is still required before those
later changes are called CI-verified.


## Fresh CI and annotation-contract repair (2026-12-08)

A push-triggered GitHub Actions run passed on commit
`c897f41770dcb7be167c9a30a092368760adf6c0` (run 115):
- 35 notebook code cells passed static syntax and research-contract checks.
- Python compilation passed for `scripts/` and `bacag/`.
- `git diff --check` passed.
- 34 unit tests passed.

The run exposed a mismatch between the annotation reader and its schema/validator.
The schema and validator now explicitly represent top-level verification and
reviewed `complete_classes`; the semantic reader explicitly excludes the
schema's `other` region from the seven-class planner target and rejects unknown
classes. Regression tests cover these cases.

This is CPU engineering validation only. It does not validate the actual
semantic annotations, train the planner, load the diffusion renderer, or
execute the GPU smoke test. The next CI run after the follow-up annotation
reader/test commits is recorded separately; do not infer GPU readiness from CI.


## Advanced confirmatory design added (2026-12-08)

Added `docs/ADVANCED_EXPERIMENT_MATRIX.md` with:
- Claim-aligned hypotheses and hard data/compute gates.
- Planner and renderer baseline/ablation matrices.
- Exact 1/3/5-shot support/query protocol and aggregation comparisons.
- Independent brand/product retrieval, layout, OCR, quality, diversity, and efficiency metrics.
- Paired statistics, cluster bootstrap, multiple-comparison correction, and human-evaluation design.
- External baseline candidates: IP-Adapter, EasyRef, MS-Diffusion, PosterMaker, and optional DreamBooth/LoRA.
- Per-run artifact requirements and paper-eligibility rules.

This is an experimental protocol, not experimental evidence. No GPU run, generation output, trained confirmatory checkpoint, or new metric result is claimed by this documentation commit.


## Verified Git-tree dataset discovery (2026-12-08)

A recursive Git-tree audit on commit `b7a9948` corrected the in-repository inventory: 43 PinkVector PNGs and 51 VintageRed PNGs (94 tracked files, 93 unique byte contents; one exact duplicate pair). The 28-record MAdVerse-derived annotation JSON has seven groups, but all 28 recorded source image paths are absent from the current Git tree. This confirms that the existing MAdVerse annotation pilot is not currently paired with its source images.

Added `docs/DATASET_DISCOVERY_2026-12-08.md` with a source-by-source acquisition assessment for PITA, CGL-Dataset v2, MAdVerse, RF1M, and conditional alternatives. These are acquisition candidates, not newly acquired training data or BACAG results. PITA is the closest product-centric ad/layout candidate; CGL is a layout-supervision candidate; MAdVerse is a potential brand-coverage source subject to source/product-ID recovery and non-commercial source terms; RF1M is a separate quality/reliability task.

No external dataset archive was downloaded in this audit. No semantic labels were verified, no product-disjoint support/query set was created, and no GPU training or new quantitative result was produced. Keep all confirmatory metrics pending.


## Legacy MAdVerse pilot audit (2026-12-08)

A reproducible descriptive audit was added on the canonical `main` branch:
- 28 records across 7 source brand groups.
- 5,519 generic layout boxes and 1,954 OCR text regions.
- OCR confidence mean 0.568, median 0.631; 820/1,954 (42.0%) below 0.5 and 1,251/1,954 (64.0%) below 0.8.
- All 28 source image paths are missing from the current repository checkout.
- The source JSON contains no stable product IDs and does not semantically classify generic layout boxes.

The OCR confidence distribution is descriptive only; confidence is not calibrated transcription correctness. No semantic ground-truth region, product identity, or model performance is inferred from this pilot. See `docs/MADVERSE_PILOT_AUDIT.md` and regenerate using `python scripts/audit_madverse_pilot.py`.

Added `scripts/acquire_madverse_metadata.py` to retrieve Zenodo annotation metadata with checksum verification. Metadata-only download is the default; multi-GB image archives require an explicit confirmation flag. This work does not claim that external archives have already been downloaded. Original ad-image copyrights remain with their respective sources; MAdVerse is non-commercial and original source-site terms apply.

The pilot audit is included in GitHub Actions. CI success will validate the audit code and tests, not image rights, semantic labels, or any GPU result.


## MAdVerse metadata acquisition completed (2026-12-08)

The metadata-only GitHub Actions workflow completed successfully on main (run 47935060003). It downloaded the official `web_annot_j.json` and `adgal_annot_j.json` files from Zenodo and verified their published checksums. The compressed artifact is available at [GitHub Actions run 47935060003](https://github.com/waqi786/BACAG/actions/runs/47935060003) under the artifact name `madverse-annotation-metadata` (14-day retention).

This is a real metadata acquisition milestone, not yet image recovery or a curated BACAG dataset. No image archive was downloaded, no exact source-image match was established, and no product IDs or semantic region labels were verified. Next step: inspect the acquired metadata schema, match source image IDs/paths to the legacy 28 records, then selectively acquire only the required image source archive after rights and compute review.


## Official MAdVerse metadata reconciliation result (2026-12-08)

A successful acquisition/reconciliation workflow on main (run 47935364338) produced a checksum-verified artifact containing the two official annotation JSON files and the pilot mapping report:
- 22,428 web metadata records and 1,947 Advert Gallery metadata records (24,375 combined).
- 578 distinct leaf-label strings in web metadata and 165 in Advert Gallery metadata; these strings are not assumed to equal the paper's 524-brand taxonomy without normalization.
- All 28 legacy pilot records match exactly one Advert Gallery metadata row by basename; 0 ambiguous and 0 missing metadata matches.
- All 28 leaf labels agree with the legacy group names; all 28 are English/newspaper-source metadata, with 27 `product` and 1 `brand` ad types.
- The combined metadata contains 14 basename-collision groups globally; the 28 pilot names are not among ambiguous matches.

This verifies source-metadata reconciliation, not the actual image bytes. No stable product IDs are provided, so product-disjoint few-shot episodes remain invalid. The audit report and mapping CSV are in the [metadata acquisition workflow artifact](https://github.com/waqi786/BACAG/actions/runs/47935364338).

A separate byte-level verification workflow (run 47935526714) is currently downloading the 925.8 MB official Advert Gallery archive to an ephemeral runner, matching the 28 files, and recording dimensions and SHA-256. It uploads only the verification manifest, never the copyrighted source images or archive. Do not treat image bytes as verified until that workflow succeeds.


## Verified MAdVerse pilot source corpus (2026-12-08)

The official Zenodo Advert Gallery archive (925,833,220 bytes; source file checksum verified during acquisition) was downloaded to an ephemeral GitHub Actions runner. The 28 legacy pilot records were each reconciled against a unique official annotation metadata record and a unique archive member. The stricter follow-up run also required the normalized full path below the `Advert_Gallery` root to agree; its pilot-verification step passed (run 47938280964, step 6). A prior end-to-end run completed all pilot verification and artifact upload successfully (run 47935526714).

Verified pilot facts:
- 28/28 source images decoded successfully.
- 28/28 source paths matched their metadata and archive members.
- 28/28 SHA-256 digests and image dimensions recorded.
- 28/28 official hierarchy leaf labels agree with the legacy group key.
- 7 source brand groups represented; no stable within-brand product IDs are present.

The checksummed image manifest is uploaded as a workflow artifact; raw images and the source ZIP are not committed or uploaded. See [pilot verification run](https://github.com/waqi786/BACAG/actions/runs/47935526714) and [strict-path verification run](https://github.com/waqi786/BACAG/actions/runs/47938280964). This establishes source-image integrity and provenance for the pilot only. It does not verify semantic boxes, product identities, redistribution rights, or generation quality.

## Annotation protocol and agreement tooling

The semantic annotation guideline and schema are now aligned on normalized `xyxy` coordinates and the seven planner classes. The current planner is explicitly single-box-per-class; multiple distinct products or CTAs must not be merged artificially to satisfy that limitation. A separate independent-review schema and validator now preserve per-annotator passes and report class-presence agreement, box IoU when both annotators mark a class present, and exact text agreement. No inter-annotator agreement score is claimed until real independent annotations exist.

Latest full research-tooling checks on commit `8a2cc00d70db7cc76e3a1e2bbf5f73f0964fb452` passed: compilation, notebook validation, all unit tests, tracked-image audit, and legacy pilot audit. See [CI run](https://github.com/waqi786/BACAG/actions/runs/47938741974).

## Full Advert Gallery archive audit completed (2026-12-08)

The complete official Advert Gallery archive audit passed on main: [workflow run 47938742081](https://github.com/waqi786/BACAG/actions/runs/47938742081). The archive (925,833,220 bytes; Zenodo-reported MD5 `35a199c4af815a9d8810cb3e3e0f575f`) was processed ephemerally.

Verified full-corpus counts:
- 1,947 annotation metadata records and 1,947 unique metadata paths.
- 1,947 archive image members and 1,947 unique archive paths.
- 1,947/1,947 images decoded successfully; zero missing, ambiguous, corrupt, or unannotated archive images.
- 1,940 unique SHA-256 contents; seven exact duplicate pairs (seven redundant files).
- 165 distinct source hierarchy leaf-label strings, 11 top-level categories, and 36 subcategories.
- 1,921 English, 21 Hindi, four Gujarati, one Telugu; 1,755 product-type and 192 brand-type advertisements.

The source hierarchy labels are not a normalized corporate-brand taxonomy: some leaves are product lines/models. The corpus is English-dominant and imbalanced (median seven images per leaf group; 22 singleton groups; 61 groups with fewer than five images). Exact duplicate pairs are listed in [docs/MADVERSE_FULL_ARCHIVE_AUDIT.md](../docs/MADVERSE_FULL_ARCHIVE_AUDIT.md). Near-duplicate variants have not yet been assessed.

The full 1,947-row SHA-256/dimension manifest, pilot manifest, and summary are attached to the workflow artifact. No raw images or archive were committed or uploaded. This is a data integrity/source-mapping result, not semantic annotation quality, product identity, or model performance.


### Few-shot feasibility ceiling from full archive counts

An image-count-only audit finds that 143/165 source leaf groups have at least two images (nominal 1-shot + query), 115/165 have at least four (3-shot + query), and 96/165 have at least six (5-shot + query). This is not product-disjoint few-shot feasibility: product IDs are absent and the leaf labels are not normalized corporate brands. The workflow emits `fewshot_capacity.json` with this limitation explicitly recorded.

## Identity curation and deduplication tooling (2026-12-08)

The main branch now includes two human-review exports:
- `taxonomy_review.csv`: one row per 165 source leaf-label groups, with blank normalized corporate-brand mapping and evidence fields.
- `identity_review.csv`: one row per 1,947 images, with stable image IDs, source path, SHA-256, and exact-duplicate group IDs; normalized brand, product, campaign, split-group, and rights fields remain pending.

The arithmetic few-shot capacity script reports 143/165 leaf groups with at least two images, 115/165 with at least four, and 96/165 with at least six. These are upper bounds only and cannot establish product-disjoint support/query because product IDs are absent.

A 64-bit dHash candidate pass has been added to the full-archive audit (Hamming distance <= 4, excluding exact SHA duplicates). Every candidate is labelled for human visual review; it is not automatically deduplicated. A fresh full archive workflow run with dHash, taxonomy, identity, and few-shot reports is currently in progress. Do not report its candidate count until its artifact is available.

The latest research-tooling CI on commit `961b627a87f25263a8ef2cd06d26ff1d2a5c3eb0` passed: Python compilation, notebook validation, unit tests, tracked-asset audit, and legacy-pilot audit. See [CI run](https://github.com/waqi786/BACAG/actions/runs/47940981265).


## Research-validity corrections and current gates (2026-12-08)

A direct audit of the notebook and active scripts found several issues that could have invalidated confirmatory results. The following corrections are now on `main`:

- Disabled the legacy four-slot/random-image-split planner training, evaluation, ablation, baseline-cloning, and report cells. These were incompatible with the seven-class planner and could produce misleading metrics.
- Separated renderer training targets from the generation/evaluation gallery. The notebook now requires `BACAG_REFERENCE_TRIPLETS_CSV` and a distinct `BACAG_EVAL_REFERENCE_TRIPLETS_CSV`; the gallery is generated only from the latter.
- Added a reference-conditioned split builder. Source/near-duplicate groups remain indivisible, while product IDs may span partitions only for the declared same-product reference channel. The builder reports products that cannot support independent train/validation/test views.
- Constrained semantic planner box decoding so every normalized rectangle remains inside the image canvas.
- Added brand- and product-cluster bootstrap options to layout evaluation and exported brand/product IDs with prediction records.
- Switched generation's global CLIP similarity diagnostic to the frozen pretrained backbone rather than trainable identity adapters. It remains a global similarity proxy, not definitive product/brand retrieval.
- Deferred clone-only external baselines until official inference is executed with matched inputs and archived outputs.

CI validation passed on commit `b2572fee9b95ba380a40a110aebde9ce5700b6a0`: notebook contract/syntax validation, Python compilation, unit tests, tracked-image audit, and pilot metadata audit. See [CI run 48000427081](https://github.com/waqi786/BACAG/actions/runs/48000427081).

**No new quantitative BACAG performance result is claimed.** The old exploratory layout IoU 0.0932 and brand similarity 0.9561 remain excluded. No semantic planner GPU run, renderer GPU smoke test, renderer multi-seed run, external baseline run, or blinded human evaluation has been completed.

The current hard blockers are:
1. independently verified corporate brand/product/source-group IDs and image rights;
2. adjudicated seven-class semantic annotations at sufficient scale;
3. scene prompts and required copy whose provenance is independent of the target layout (otherwise label the condition as oracle);
4. multi-instance semantic regions or an explicitly narrowed one-box-per-class task;
5. independent region-level retrieval/layout/OCR/human evaluation;
6. authorized GPU smoke tests, checkpoint reload, intervention tests, and multi-seed training;
7. fair official baseline execution.

See [the 8 December research code audit](../docs/RESEARCH_CODE_AUDIT_2026-12-08.md) and [the reference-conditioned split contract](../docs/REFERENCE_SPLIT_CONTRACT.md).


### Additional data-integrity safeguards

- Source/near-duplicate `split_group` IDs are now global across brands in the reference sampler, split builder, and dataset-manifest audit. This prevents the same duplicate/campaign group from crossing partitions under different brand labels.
- The semantic planner dataset reader now rejects individual regions whose verification status is not `adjudicated` or `double_annotator_agreement`, even if the parent image record is marked adjudicated. A regression test covers this failure mode.
- The manuscript now distinguishes the implemented planner and renderer objectives. It does not claim a renderer text/layout loss that is not implemented. Target-derived OCR copy and reverse-engineered scene prompts must be labelled oracle conditions until their input provenance is independently established.

The region-verification and global source-group regression suite passed on commit `6e91f1e273e21d177836509436213b2e7c41c8b0`: [CI run 48000851133](https://github.com/waqi786/BACAG/actions/runs/48000851133).


### Latest repository validation — 8 December 2026

The current `main` head `cc1b330f9b943fc6941b1074ad8f28e2d5007532` passed the full GitHub Actions job:
- Python compilation;
- notebook contract validation;
- **84 unit tests passed**;
- tracked source-image inventory audit;
- MAdVerse pilot image/metadata audit;
- audit artifacts uploaded.

Run: [CI 48002055484](https://github.com/waqi786/BACAG/actions/runs/48002055484).

The MAdVerse curation pipeline now also includes a DINOv2 nearest-neighbour candidate-pair generator and a two-reviewer/adjudication validator. These tools propose and validate human identity decisions; they do not automatically assign product IDs. No GPU model training or confirmatory generation experiment has been run.


### Product-reference channel isolation

A further architecture audit found that the product-reference encoder was receiving a full advertisement, which could leak brand/logo/typography/layout information into the product-identity stream. The active planner and renderer pipelines now reject full-ad product references and require a separate crop produced by `scripts/build_product_reference_crops.py` from exactly one adjudicated semantic product region. Crop path, annotation ID, and SHA-256 are stored in the manifest and checked at training, prediction, renderer loading, and generation evaluation. Multi-instance product ads remain excluded under the current one-box-per-class design.

This is an implementation safeguard only. No crop-enriched gold manifest or GPU experiment has yet been produced.


### Stronger target-disjoint support protocol (supersedes earlier split notes)

The earlier reference-conditioned split design allowed product IDs to appear among training and evaluation targets. That design is superseded and must not be used. The active `build_reference_conditioned_splits.py` now assigns one support-only source group per product and places all remaining source groups for that product into exactly one target partition. Product IDs are disjoint across train/validation/test targets; support images are never targets. Both brand-style references and the same-product crop are drawn from the support pool.

Default capacity gates require at least three train products, three validation products, and three test products per seen brand, plus at least (k+1) support product IDs for (k)-shot style references. Held-out-brand evaluation uses the same support-only pool and product-disjoint held-out query targets. This is product-unseen generation conditioned on a separate product reference, not generation without product references.

All old manifests built under the previous train-reference/product-overlap rule are invalid for confirmatory experiments and must be regenerated. Crop-enriched manifests must then be rebuilt from adjudicated product-region annotations.


### Current code validation after support-only/crop changes

The research-tooling workflow passed on commit `08dc4480c8aa3708f946f4149e6ed701f9b19ad2`: Python compilation, notebook research-contract validation, **88 unit tests**, tracked-image audit, and MAdVerse pilot audit. The subsequent `676341b` change only makes the README split-capacity defaults explicit.

The full MAdVerse DINOv2 candidate-generation workflow is currently running after a correction to the extracted archive root. Its result is not yet available; no candidate-pair artifact or product ID has been claimed.


### Reference-support isolation correction

A further leakage audit found that a single shared support pool would let validation/test reference images appear as conditioning inputs during training. The active split builder now creates separate `train_support`, `validation_support`, `test_support`, and `heldout_support` pools. Triplet sampling, planner training/prediction, and renderer loading enforce the pool matching each target split. For (k)-shot style support, every pool must contain at least (k+1) distinct products; the builder automatically raises the minimum target-product capacity to satisfy this requirement. Old manifests using a shared `support` split are invalid and must be regenerated.


## Metrics/evaluation tooling extension (2026-12-08)

Added a claim-aligned metrics standard covering brand/product retrieval, semantic layout, OCR text fidelity, spatial constraints, blinded human evaluation, diversity, efficiency, matched baselines, and required artifacts. Added dependency-light metric primitives for normalized text exact match/CER/WER, retrieval Recall@k/AP/MRR, box IoU/GIoU/center error, and layout safe-margin/protected-overlap violations.

Added paired cluster-aware statistical comparison tooling with cluster bootstrap confidence intervals, exact sign-flip tests for up to 16 clusters (Monte Carlo above that), paired effect sizes, and Holm correction. Inputs require matched query IDs and the same independent cluster identity across methods.

Validation boundary:
- CI run 48017650569 passed on commit f4d3faddac48af3f23d02a1c1da69e2c0df01475, including the paired-statistics tooling and its unit tests.
- The subsequent metric-primitives module and tests were committed after that successful run; their fresh CI runs were queued/in progress at the time of this note.
- These are evaluation tools and protocol improvements only. They do not constitute model evaluation or generation results.
- No new GPU training, matched baseline generation, human study, or confirmatory BACAG performance numbers are claimed.


## Local prototype and metric-pipeline extension (2026-12-08)

Implemented after the prior engineering checkpoint:
- Local browser-based composition studio in `bacag/local_app.py`, bound to loopback by default and rejecting asset paths outside its configured root.
- Deterministic campaign composition CLI in `scripts/run_compositor.py`, with PNG output, JSON validation report, and input/output SHA-256 hashes.
- Example campaign project manifest in `configs/example_campaign.json`.
- Per-creative OCR and identity-retrieval metric exporter in `scripts/evaluate_creatives.py`. OCR hypotheses must be produced by a frozen OCR engine; the script does not run OCR or generate images.
- Paired cluster-aware statistical analysis in `scripts/compare_paired_metrics.py`, now requiring complete paired records, consistent cluster IDs, and supporting metric-specific direction normalization for mixed metrics.
- Metric primitives, evaluation protocol, tests, and README/runbook documentation.

Evidence boundary:
- The local studio and CLI perform deterministic composition only; they do not run the diffusion model or verify visual brand/product identity.
- The metric exporter consumes predictions; it does not create OCR predictions or identity embeddings.
- CPU CI can verify code, geometry, text-metric arithmetic, report creation, and local HTTP behavior. It cannot establish image-generation quality or scientific superiority.
- Confirmatory GPU training, matched baseline generation, held-out-brand testing, human preference evaluation, and statistically supported performance gains remain pending.


## Learned brand-set aggregation and HPC execution templates (2026-12-08)

Added a permutation-invariant brand-reference set encoder to the semantic planner:
- Transformer self-attention over each unordered 1/3/5-reference set without positional embeddings.
- Learned query pooling produces one brand representation per query.
- The aggregator is included in planner optimizer parameters and saved in checkpoints.
- Inference loads the trained set encoder; legacy checkpoints without it explicitly fall back to mean pooling with a warning.
- Unit tests check reference-order invariance, variable set sizes, and gradient flow.

Added generic one-GPU SLURM templates for three-seed planner and renderer runs, plus HPC execution guidance. These templates have not been submitted to a cluster in this work session. GPU execution still requires verified data manifests, a compatible environment, and sponsor/allocation approval.

Validation boundary: unit tests can establish permutation invariance and gradient connectivity for the set encoder, but only training and matched 1/3/5-shot experiments can establish whether it improves brand fidelity over mean pooling.


## Matched aggregation ablation execution path (2026-12-08)

The planner training and inference scripts now support two explicitly recorded brand-reference aggregation modes:
- `attention`: learned permutation-invariant Transformer set encoder with learned query pooling.
- `mean`: arithmetic mean of normalized per-reference features.

The checkpoint records the aggregation mode and, when applicable, the trained set-encoder weights. The inference script loads the matching path. The planner HPC template runs both modes with seeds 17, 42, and 2026 on identical fixed manifests, producing a matched six-run comparison. This is an executable experiment design, not a completed GPU result; no performance winner is claimed.

## End-to-end identity-evaluation tooling extension (2026-12-08)

Added:
- `scripts/extract_generated_region_crops.py`: extracts predicted product/logo regions from generated outputs and records whether boxes are predicted or oracle.
- `scripts/build_identity_retrieval_predictions.py`: ranks generated crops against frozen, human-verified brand/product galleries with DINOv2; it does not assign identity labels.
- `scripts/evaluate_creatives.py`: computes OCR exact/CER/WER and retrieval Recall@K/AP/MRR rows for paired analysis.
- Tests for crop extraction and frozen gallery ranking.

The CI run covering these additions passed 120 unit tests at commit `dc775e24cac07463919e5a49ad7aea57bb31cdca`. These are software validation results, not advertisement-generation performance results. The current branch has subsequent documentation/validation changes and is running fresh CI.
## Layout paired-metric export (2026-12-08)

The box evaluator now exports per-image macro and class-wise layout metrics in the same long-form schema used by paired cluster-aware inference. This enables paired attention-vs-mean and method-vs-baseline layout comparisons on identical query IDs. CI passed 123 unit tests at commit `ea4f1fa6951094a1868a3cb0b8ffb085d90c105a`; the later changes in this area were documentation-only. No layout-generation performance numbers are claimed.
## Spatial constraint evaluation tooling (2026-12-08)

Added `scripts/evaluate_layout_constraints.py` to export per-query safe-margin violations, product/text overlap, missing required regions, and text-overflow rates in the paired metric schema. The box evaluator also exports per-image macro/class layout outcomes. CI passed 126 unit tests at commit `fedf93ceee616536bad1ca3ff6e5c529962bcc66`. These tests validate metric and pipeline code only; no generated creative was evaluated.
