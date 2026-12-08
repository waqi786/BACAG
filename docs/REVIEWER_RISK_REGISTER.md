# BACAG reviewer-risk register and mitigation plan

This register maps predictable reviewer objections to concrete evidence requirements. Status refers to repository engineering or evidence as of 2026-12-08; a code artifact is not treated as a completed experiment.

| Likely reviewer objection | Why it matters | Required mitigation/evidence | Current status |
|---|---|---|---|
| "Advertisement generation and product poster generation already exist." | PosterMaker, T-Stars-Poster, Design Your Ad, and ReliableAd are close task neighbours. | Narrow novelty to the verified conditioning factorization and claim-specific evaluation; compare against executable closest methods. Never claim first ad generator or first product poster system. | Related-work section strengthened; external baseline runs pending. |
| "Multi-reference conditioning is not new." | EasyRef and other reference methods already aggregate groups of images. | Compare attention set aggregation against arithmetic mean, single-reference, and a compatible EasyRef baseline; isolate brand-style references from the query-product channel. | Attention/mean code and six-run planner protocol implemented; GPU runs pending. |
| "Layout-guided personalization already exists." | MS-Diffusion provides layout-guided multi-subject personalization. | Treat it as an external structural baseline where compatible; distinguish ad-specific semantic classes and exact-copy constraints from generic object boxes. | Baseline plan documented; reproduction pending. |
| "The dataset does not support product-disjoint few-shot claims." | MAdVerse source leaf labels are not verified product IDs. | Two independent identity reviewers, adjudication, source/campaign grouping, product-disjoint splits, and explicit not-evaluable cases. | Archive integrity passed; DINO proposals pending human review; no gold product IDs. |
| "The dataset may not be legally usable." | Image checksum or public availability does not grant redistribution/training rights. | Record source terms and per-source rights status; obtain permission where required; keep raw third-party images out of GitHub/public artifacts. | Rights review pending. |
| "There is identity or target leakage." | Product support, brand support, target OCR, or target-derived prompts can leak evaluation information. | Freeze partition-specific support pools; brand refs from distinct products; separate same-product channel; independently author copy/scene brief; publish hashes and split audit. | Split/reference code and checks exist; fully curated manifest pending. |
| "The planner is trained on weak or noisy labels." | OCR boxes and generic layout boxes are not semantic ground truth. | Use double-annotated/adjudicated seven-class boxes; mask unknown labels; report class support and agreement. | Annotation tooling exists; verified full dataset pending. |
| "The method is not actually connected end to end." | Standalone modules do not prove the renderer consumes the same conditions at training and inference. | GPU forward/backward smoke test; assert non-zero finite gradients for intended modules; checkpoint reload; fixed-seed inference parity; inspect spatial-control consumption. | Planner set encoder code exists; diffusion integration and GPU smoke test pending. |
| "The baselines are unfair." | Different references, prompts, steps, seeds, or generation budgets invalidate comparisons. | Freeze a shared query/reference/brief/seed manifest; record every baseline limitation; run official checkpoints where feasible; include failed outputs in denominators. | Matrix and tooling documented; baseline generations pending. |
| "The evaluation uses circular or weak metrics." | A trainable identity encoder or whole-image CLIP similarity can reward its own objective or background. | Freeze independent evaluators; use region crops and hard negatives; report Recall@K/mAP, OCR exact/CER/WER, layout IoU, and separate human judgments. | Metric primitives and protocol implemented; evaluators/predictions pending. |
| "Statistical significance is overstated." | Images within brands/products are correlated; many metrics inflate false positives. | Paired complete query sets, claim-specific cluster bootstrap, sign-flip tests, effect sizes, Holm correction, predeclared primary endpoint. | Paired analysis script and tests implemented; real paired outputs pending. |
| "Only attractive examples are shown." | Cherry-picked qualitative examples hide failures. | Publish fixed-seed panels for every method and a failure taxonomy (product drift, logo error, OCR, layout, artifacts, missing output). | Figure plan documented; generated panels pending. |
| "The human study is biased or underpowered." | Unblinded, unbalanced ratings cannot support preference claims. | Randomized blinded pairwise protocol, independent raters, attention checks, agreement, exclusions, and cluster-aware uncertainty. | Protocol documented; study not run. |
| "The paper combines incompatible quality dimensions into one score." | Aesthetic quality can trade off against product/text/layout fidelity. | Report a metric profile and Pareto trade-offs; avoid unvalidated composite scores. | Protocol documented. |
| "The system is not reproducible." | Checkpoints, splits, seeds, model versions, and failures may be missing. | Archive run manifests, hashes, configs, environment, raw predictions, outputs, logs, and metric versions. | Seed runners now record hashes/environment; GPU artifacts pending. |

## Submission gates

A submission should not claim the central empirical contribution until all of the following are true:

1. The data source and use rights are documented.
2. Product/brand identity and semantic annotations are independently reviewed and adjudicated.
3. Seen-brand and held-out-brand manifests are frozen and audited.
4. The learned brand set encoder and renderer pass GPU smoke, gradient, reload, and inference-parity tests.
5. The full planner/renderer and matched baselines are run with at least three training seeds where applicable.
6. Brand, product, layout, and OCR outputs are evaluated on identical held-out query episodes.
7. Paired cluster-aware intervals and multiplicity-corrected tests are regenerated from raw per-query outputs.
8. Human preference claims are supported by a blinded study; otherwise remove those claims.
9. All failures, exclusions, and limitations are reported.
10. Every abstract/conclusion claim is traceable to a result artifact.

**Decision rule:** if a gate cannot be completed, narrow the paper's claim and state the limitation. Never replace missing evidence with synthetic scores, copied literature numbers, or expected improvements.
