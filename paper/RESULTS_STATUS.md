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
