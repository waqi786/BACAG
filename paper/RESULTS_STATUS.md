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
