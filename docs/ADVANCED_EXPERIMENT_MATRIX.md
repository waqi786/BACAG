# BACAG advanced confirmatory experiment matrix

**Purpose.** This document turns the research plan into an executable, claim-aligned experiment matrix. It does not contain measured results. Every row must be backed by generated outputs, raw predictions, logs, a frozen split manifest, and a checkpoint hash before it can be reported in the paper.

## 1. Core hypotheses

- **H1 — Brand consistency:** multi-image brand support improves brand-level retrieval/style consistency over prompt-only and single-reference conditions, without copying the support product.
- **H2 — Product preservation:** a separate same-product reference improves query-product identity versus brand-only generation.
- **H3 — Layout control:** semantic planning improves class-wise layout adherence versus no-layout and oracle-layout controls.
- **H4 — Text fidelity:** explicit text conditioning/rendering improves exact text recovery and reduces CER/WER versus prompt-only text generation.
- **H5 — Disentanglement:** separating brand support and product reference reduces brand/product feature leakage relative to a single mixed-reference stream.

These are hypotheses, not expected outcomes. A failed hypothesis is a valid research result.

## 2. Data gates before confirmatory training

1. Curate source provenance, redistribution/use permission, and exact image hashes.
2. Establish stable brand, product, source-image, and near-duplicate group IDs from provenance or human review. Never infer them from filenames.
3. Create an untouched test set. For reference-conditioned evaluation, reserve one support-only source group per product in the matching partition-specific pool (`train_support`, `validation_support`, `test_support`, or `heldout_support`) and assign all remaining groups for that product to exactly one target partition. Product IDs are disjoint across train/validation/test targets. Each target partition draws both same-product crops and distinct-product brand-style references only from its own pool; evaluation support is never exposed to training. For held-out-brand evaluation, hold out entire brands before fitting or hyperparameter selection.
4. Independently annotate semantic boxes and text. Explicitly mark reviewed present/absent classes. Double-annotate a predeclared subset and adjudicate disagreements.
5. Publish counts by brand, product, image, source group, class, and split; publish exclusions and missingness.
6. Do not treat generated/augmented variants as independent source examples. Keep every derivative of an original source image in the same split.

The current seven-brand/28-record annotation pilot is not a confirmatory dataset for broad generalization. Do not run a large sweep on it and then present narrow confidence intervals.

## 3. Planner experiment matrix

| ID | Planner condition | Question |
|---|---|---|
| P0 | Dataset class-frequency / train-only geometric baseline | Does the learned planner beat a non-neural prior? |
| P1 | Image/text prompt features only | Value of visual brand/product references |
| P2 | Brand support only | Brand signal contribution |
| P3 | Brand + product reference, separate channels | Added product-specific context |
| P4 | Full planner (brand + product + text + optional logo/scene) | Main planner |
| P5 | Full planner without brand input | Brand ablation |
| P6 | Full planner without product input | Product ablation |
| P7 | Oracle ground-truth boxes/presence | Upper bound for renderer layout conditioning |

Report per-class presence precision/recall/F1, per-class IoU, macro mIoU, center/size error, and class support counts. For absent classes, evaluate only classes explicitly reviewed in `complete_classes`. Bootstrap by image ID; for cross-brand claims also provide brand-clustered intervals. Oracle boxes are an upper-bound diagnostic, not a deployable baseline.

## 4. Renderer baseline matrix

All rows use identical query items, prompts, product references where applicable, output resolution, negative prompts, sampler, inference steps, guidance scale, seeds, and generation budget. If a baseline cannot accept a particular condition, document that limitation and do not silently give it extra information.

| ID | Method / condition | Inputs |
|---|---|---|
| G0 | Frozen base diffusion, prompt-only | Prompt |
| G1 | Product-only reference adapter | Prompt + product reference |
| G2 | Brand-only multi-reference adapter | Prompt + 1/3/5 brand refs |
| G3 | Brand + product, simple mean reference aggregation | Prompt + brand refs + separate product ref |
| G4 | G3 + semantic layout | G3 inputs + predicted layout |
| G5 | Full BACAG | All inputs + all validated objectives |
| G6 | Full BACAG with oracle layout | G5 with GT layout; diagnostic upper bound |
| G7 | Full BACAG without brand identity objective | Objective ablation |
| G8 | Full BACAG without product identity objective | Objective ablation |
| G9 | Full BACAG without text/layout objective | Objective ablations, run separately |

External method candidates, subject to architecture compatibility, licenses, official checkpoint availability, and identical test inputs:

- **IP-Adapter**: strong reference-conditioned diffusion baseline; use the compatible official variant and report exact backbone/weights.
- **EasyRef**: relevant multi-reference aggregation baseline. It specifically targets consistent visual traits across a group of reference images and provides MRBench; compare only if the official implementation can be run on the same BACAG inputs/domain.
- **MS-Diffusion**: layout-guided multi-subject personalization baseline. It is not an advertising-specific method; use as a structural/layout comparison, not claim it is a direct ad-generation competitor.
- **PosterMaker**: closest product-poster/text-rendering baseline. Run its official model/code if the checkpoint, license, and compute are available. Match subject image, required copy, layout and output budget.
- **DreamBooth/LoRA**: optional adaptation-based baseline. Report adaptation data, steps, wall-clock, and per-brand storage; do not compare its test-time training budget invisibly against tuning-free methods.

If a method cannot be executed faithfully, list it as unavailable and explain why; do not copy its published score into BACAG's table.

## 5. Few-shot design

For each evaluable brand, compare exactly 1, 3, and 5 brand-support shots. Brand shots must be from distinct products and exclude the query product. The product reference is a separate same-product input and must not count toward the brand-shot number.

- Use at least five deterministic support resamples per brand/shot when the dataset supports it.
- Reuse the same query set across all methods and shot conditions.
- Report per-brand scores and macro-average across brands.
- Mark a brand/shot condition not evaluable if there are insufficient distinct support products plus independent query products.
- Report both within-brand held-out-product results and held-out-brand few-shot results; do not merge them into one headline number.

Compare aggregation methods: (a) single reference, (b) arithmetic mean of normalized embeddings, (c) concatenation/resampler if supported, and (d) learned permutation-invariant set/attention aggregation. Keep embedding dimension and conditioning capacity controlled. The learned aggregator must be trained only on training brands/products and evaluated on held-out identities.

## 6. Generation metrics

Do not use one metric as a proxy for all quality dimensions.

| Dimension | Primary metric | Secondary / diagnostic |
|---|---|---|
| Brand identity | Brand-gallery retrieval Recall@1 / mAP using a frozen evaluator and brand/logo region where available | Multi-reference cosine similarity, blinded brand-fidelity rating |
| Product identity | Product-gallery retrieval Recall@1 using product crops/masks | DINOv2/CLIP image similarity, human product-match rating |
| Layout | Class-wise IoU and presence F1 | Center/size error, overlap/occlusion violations |
| Text | OCR exact-string rate and CER | WER, normalized edit distance, line/region alignment |
| Prompt adherence | Frozen text-image alignment evaluator | Human instruction-following rating |
| Visual quality | Blinded human realism/quality preference | FID/KID only with sufficiently large, matched distributions |
| Diversity | Pairwise LPIPS / embedding diversity across fixed prompt seeds | Human diversity rating |
| Efficiency | Median and p95 latency, peak GPU memory, failure rate | Trainable parameters, checkpoint size |

Evaluator leakage controls:
- Freeze evaluator model/version before test evaluation.
- Do not use the same trainable identity encoder as the only evaluator for the identity loss it optimized.
- Use region crops/masks for product and logo identity; whole-image similarity can be dominated by background.
- Calibrate retrieval galleries with hard negative products/brands from the same broad category.
- Report OCR engine/version, language, and exact normalization rules.
- FID/KID are distribution-level metrics; do not report them from a tiny test set or per-image pairs.

## 7. Statistical protocol

- Primary unit: independent query source group; product is the cluster for product-level claims and brand is the cluster for cross-brand claims. Do not treat images within one brand/product cluster as independent.
- At least three independent training seeds for model-level variability, plus fixed support resamples for few-shot variability. Seeds are not independent data points.
- Report n, mean, SD, median where useful, and 95% cluster-bootstrap CIs.
- Use paired comparisons on identical query items. Use paired permutation or Wilcoxon signed-rank where appropriate; report effect size and exact p-value.
- Correct families of multiple comparisons (e.g. Holm correction). Predeclare primary outcomes and the single primary full-model comparison.
- Include generation failures and missing outputs in the denominator; provide failure categories.
- Human evaluation: blinded randomized pairwise order, balanced prompts, at least two independent raters per item if feasible, agreement statistics, and a predeclared adjudication policy.

## 8. Compute and execution gates

1. Environment capture: commit, Python/PyTorch/CUDA, driver, GPU model/memory, package lock, base-model revision, dataset/split hashes.
2. CPU preflight and manifest validation.
3. One-batch GPU forward/backward; independently verify diffusion, brand, and product gradients.
4. Save/reload checkpoint into a fresh process; compare model and optimizer state and reproduce a fixed inference seed.
5. Generate a small fixed smoke panel; inspect images and logs.
6. Run one-seed short pilot and profile memory/time.
7. Freeze configs and manifests; run three seeds.
8. Generate all baseline outputs on identical queries.
9. Evaluate raw outputs and run paired statistics.
10. Archive all artifacts before writing result claims.

No long training on a shared login node. No GPU job should be submitted without an approved allocation and known resource limits.

## 9. Required artifacts per run

Each run directory must contain:
- `config.yaml`, git commit, package/environment snapshot
- hashes of dataset manifest, annotation files, split manifests, reference manifests
- seed, support resample ID, exact model/checkpoint revisions
- stdout/stderr logs, timing, peak memory, exit status
- generated images and per-query metadata
- raw model predictions / OCR outputs / retrieval rankings
- metrics JSON with sample counts and bootstrap seed
- failures JSONL and exclusion reasons

A result is paper-eligible only when its artifact set is complete and independently reproducible.

## 10. Literature anchors for baseline selection

- PosterMaker (CVPR 2025): product-poster generation with explicit text rendering and subject fidelity. Official project: https://poster-maker.github.io/
- MS-Diffusion (ICLR 2025): layout-guided multi-subject zero-shot personalization. Official code: https://github.com/MS-Diffusion/MS-Diffusion
- EasyRef (ICML 2025): multi-reference group-image conditioning and MRBench. Paper: https://proceedings.mlr.press/v267/zong25a.html
- Design Your Ad (CVPR 2026): personalized advertising image/text generation; useful recent task framing and comparison candidates. Paper: https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_Design_Your_Ad_Personalized_Advertising_Image_and_Text_Generation_with_CVPR_2026_paper.pdf
- ProductConsistency Benchmark (2026): product-identity and text-fidelity diagnostic benchmark; use only as an external subtask if its license and data protocol fit, not as a replacement for real ad-layout evaluation. https://huggingface.co/datasets/FractalAIResearch/ProductConsistency-Benchmark

These works are comparison candidates and methodological anchors, not evidence that BACAG has been evaluated against them.
