# BACAG: Advanced Research Proposal and Methodology

**Working title:** BACAG: Disentangled Brand, Product, and Layout Conditioning for Reliable Advertisement Creative Generation

**Status:** Research proposal and target system specification. This document does not claim that proposed extensions are implemented or experimentally validated. The repository already contains important data, split, annotation, planner, and renderer infrastructure; the full compositional renderer and confirmatory experiments remain gated on verified data and GPU execution.

## 1. Research objective

BACAG studies reliable advertisement generation from a short creative brief and a small set of brand references. The output must satisfy four independent requirements:

1. **Brand fidelity:** match reusable brand style without copying a support image's product or layout.
2. **Product fidelity:** preserve the exact requested product rather than a visually similar substitute.
3. **Semantic composition:** place product, logo, headline, body copy, price, CTA, and background in valid, readable regions.
4. **Copy correctness:** preserve user-supplied text and approved brand assets exactly.

The objective is constrained, reference-conditioned advertisement composition, not merely attractive image synthesis.

## 2. Central research idea

The key design principle is **disentangled conditioning plus deterministic asset fidelity**.

- A set of brand references describes reusable brand style, not the query product.
- A separate product asset/crop identifies the exact product.
- An optional verified logo asset identifies the exact logo.
- Structured copy stores exact headline, body, price, and CTA strings.
- A semantic layout plan specifies regions, relationships, safe margins, and hierarchy.
- A scene brief describes background and campaign mood independently of the target layout.

The system generates the background and supporting visual environment, preserves or composites the supplied product asset, and renders exact text/logo assets in a deterministic composition stage. This hybrid design targets two common diffusion failure modes: product drift and malformed typography.

## 3. Research questions and hypotheses

- **RQ1 — Brand transfer:** Does a permutation-invariant multi-reference brand encoder improve brand-style retrieval and human-rated consistency over one-reference and pooled-feature baselines?
- **RQ2 — Product preservation:** Does a dedicated product channel plus verified product cutout/compositing reduce product substitution and geometric distortion?
- **RQ3 — Layout control:** Does a semantic layout planner with spatial controls improve class-wise region adherence over prompt-only and oracle-layout controls?
- **RQ4 — Exact copy:** Does deterministic typography composition improve exact text match and reduce OCR error compared with diffusion-only text generation?
- **RQ5 — Joint quality:** Does the complete system improve constraint satisfaction without unacceptable degradation in aesthetics, diversity, latency, or editability?
- **RQ6 — Data efficiency:** How do 1-, 3-, and 5-shot brand support sets affect performance and compute?

Pre-registered hypotheses (not results):
- H1: Multi-reference brand conditioning improves brand-reference retrieval over prompt-only, one-reference, and mean-pooled reference baselines.
- H2: Product-asset preservation reduces product-region identity error versus image-reference-only generation.
- H3: Predicted semantic layout improves region IoU and constraint satisfaction versus no-layout generation.
- H4: Deterministic copy/logo composition achieves higher exact-string fidelity than diffusion-only text rendering.
- H5: The full system improves the joint constraint-satisfaction profile. Every metric is still reported separately.

A hypothesis is supported only by a frozen test protocol and uncertainty estimates. Negative or mixed findings must be reported.

## 4. Formal task definition

For each generation episode:
- R_b = {r_1, ..., r_k}, k in {1, 3, 5}, is a brand reference set from distinct products, excluding the query product.
- P_q is the separate exact-product asset or verified crop.
- A_q is an optional transparent/segmented product cutout derived from an authorized asset.
- L_q is an optional verified logo asset.
- C_q contains exact headline, body, price, and CTA strings.
- S_q is a human-authored scene brief independent of the target image and layout.
- z_q contains output format, aspect ratio, and user constraints.
- Y_q is the held-out target used only for supervision and evaluation.

The planner predicts semantic layout M_hat = F(R_b, P_q, C_q, S_q, z_q), including class masks/boxes, visibility, reading order, alignment, safe margins, and pairwise constraints. The renderer produces background B = G(R_b, P_q, S_q, M_hat, z_q). The compositor produces final creative Y_hat = C(B, M_hat, P_q, A_q, L_q, C_q).

The target Y_q is never a conditioning input. Target-derived OCR copy or reverse-engineered scene prompts are oracle conditions and are excluded from user-brief generalization claims.

## 5. Methodology

### 5.1 Data governance and evidence-first curation

Every sample requires stable source ID, source URL/record, rights status, checksum, brand ID, product ID where verifiable, source/near-duplicate group, and annotation provenance. Rights review is separate from annotation quality. A technically usable image is not automatically cleared for training or redistribution.

MAdVerse Advert Gallery is a candidate source, not an automatic gold benchmark. Its taxonomy labels do not establish same-product identity. DINOv2 similarity prioritizes human review only. Product IDs are accepted only after two independent reviewer decisions and adjudication. Raw third-party images must not be placed in public artifacts unless underlying rights permit redistribution.

### 5.2 Annotation schema

Seven primary classes: product, logo, headline, body copy, price, call to action, and background.

Each region stores normalized coordinates, polygon/mask where available, text string for text regions, visibility, occlusion, annotator ID, review status, and evidence. Present, reviewed-absent, and unknown are distinct states. Unknown is never converted into a negative label. Multi-instance regions must be represented as sets; if the current one-region-per-class code path is used, multi-instance examples are excluded from that experiment and the limitation is reported.

A predeclared subset is double-annotated. Report class-wise agreement, box IoU agreement, text transcription agreement, adjudication rate, and exclusions.

### 5.3 Leakage-safe episode construction

The split unit is the global source/near-duplicate group, with product-disjoint target partitions. Each target partition has an isolated support pool:
- train targets use train_support;
- validation targets use validation_support;
- test targets use test_support;
- held-out-brand targets use heldout_support.

Brand-style references are from the same brand but different products. The product-reference channel uses a different image/source group of the exact query product. No support image is a target. Validation/test support is never visible during training. Held-out brands are excluded from base-model training and model selection. Same-product support is intentionally supplied; this is not product-unseen evaluation.

Freeze split manifests and hashes before training. Publish counts by brand/product/source group/class/split and every exclusion.

### 5.4 Disentangled reference encoders

**Brand encoder.** Encode each brand reference independently with a visual backbone. Aggregate the set with a permutation-invariant Set Transformer or attention pooling module. Reference ordering must not affect the output. Brand references must represent distinct products.

**Product encoder.** Encode the separate verified product crop/cutout. Use global and local features to preserve category, shape, color, and distinguishing details. Never feed the full reference advertisement to this channel because it contains typography and layout.

**Logo/copy channels.** Keep exact logo assets and exact copy strings separate from brand style. A supplied logo is an explicit design input; if unavailable, do not fabricate an official logo.

### 5.5 Semantic layout planner

Predict a set of semantic regions rather than arbitrary boxes. Each region contains class, box/mask, presence probability, and optional text role. A graph layer represents constraints such as headline-product hierarchy, CTA safe zone, logo zone, price proximity, text/product non-overlap, and canvas margins.

Use set-prediction loss with Hungarian matching for multi-instance regions when implemented. For the current one-region-per-class path, use class-masked box/presence losses and restrict the evaluation subset accordingly. Geometry must be valid by construction. Report raw and post-constraint predictions; do not hide planner failures through correction.

### 5.6 Spatially controlled background generation

The renderer receives brand representation, scene brief, product representation, and spatial control derived from predicted layout. Spatial control must influence the denoiser through a verified mechanism such as class-specific control maps, region-aware cross-attention, or compatible ControlNet. A box prediction merely logged but never consumed by the renderer is not layout conditioning.

Generate background/supporting scene while reserving product and text/logo zones. The product region may be inpainted or harmonized around the exact product cutout. Compare this compositional strategy against reference-adapter-only and generated-product-only variants.

### 5.7 Deterministic typography and asset compositor

The final composition stage places exact headline/body/price/CTA strings using a typography engine and places supplied logo assets without diffusion rewriting. It performs line breaking, font-size fitting, contrast checks, safe-margin checks, and overlap checks. If a string cannot fit, return a structured warning; do not silently omit or alter characters.

This is a proposed core contribution and must be implemented and ablated before claiming exact text fidelity. Evaluate diffusion-only, compositor-only, and hybrid variants.

### 5.8 Training objectives

Only include losses whose implementation and gradient path are verified:

L_total = lambda_diff L_diff + lambda_brand L_brand + lambda_product L_product + lambda_layout L_layout + lambda_relation L_relation + lambda_quality L_quality.

- Diffusion denoising loss: standard noise-prediction objective.
- Brand loss: contrastive/multi-positive objective aligning generated style features with the brand reference set while discouraging support-image copying.
- Product loss: crop-level feature/identity consistency between supplied product and final product region; preserve the original asset where compositing is used.
- Layout loss: class-masked L1/GIoU/box and presence losses; mask unknown labels.
- Relationship loss: penalties for overlap, margin violation, and reading-order constraints.
- Quality objective: only a validated differentiable objective or human preference optimization with documented protocol. CLIP score is not ground-truth aesthetics.

Exact copy correctness is guaranteed by the deterministic compositor, not by pretending OCR is a training loss.

### 5.9 Training/inference parity

Use the same conditioning API in training and inference. Log every modality and its source. Freeze base diffusion weights where appropriate and train declared adapters/LoRA modules. Assert optimizer coverage, trainable parameter counts, finite losses, non-zero gradients, checkpoint reload, deterministic seed behavior, and condition-intervention sensitivity.

## 6. Methodology figures

Editable Mermaid sources:
- End-to-end architecture: ../figures/bacag_architecture.mmd
- Dataset and evaluation protocol: ../figures/bacag_data_and_evaluation.mmd
- Prototype workflow: ../figures/bacag_prototype_flow.mmd

These are target-method diagrams. Before submission, verify every block against executable code and visibly mark modules not yet implemented.

## 7. Baselines and fair comparisons

All methods receive the same query set, product asset, allowed brand references, copy, aspect ratio, resolution, sampler, inference steps, seeds, and compute budget wherever supported. Record incompatibilities.

Internal baselines:
- B0 prompt-only diffusion.
- B1 product-reference adapter only.
- B2 brand-reference adapter only (1/3/5-shot).
- B3 simple mean-pooled brand + product references.
- B4 brand + product + predicted layout.
- B5 brand + product + oracle layout (diagnostic upper bound, not deployable baseline).
- B6 full BACAG without brand objective.
- B7 full BACAG without product preservation.
- B8 full BACAG without spatial layout control.
- B9 diffusion-only text versus deterministic compositor versus hybrid.

External candidates subject to code, weights, license, and compute availability:
- IP-Adapter as reference-conditioning baseline.
- EasyRef as multi-reference aggregation candidate.
- MS-Diffusion as layout/multi-subject conditioning candidate.
- PosterMaker as poster/text generation candidate.
- DreamBooth/LoRA as adaptation baseline, with per-brand training budget explicitly reported.

Do not compare paper-reported numbers across different datasets as matched results. Mark unavailable reproductions as unavailable, with reasons.

## 8. Evaluation dashboard

**Brand:** brand-reference retrieval Recall@1/5, embedding similarity, style attribute agreement, human brand-consistency rating, and support-copy leakage audit.

**Product:** product retrieval Recall@1/5 against hard negatives, product-region DINO/CLIP similarity, segmentation overlap where ground truth exists, product substitution rate, and blinded identity recognition.

**Layout:** class-wise IoU/mIoU, GIoU, center/size error, presence precision/recall/F1, pairwise constraint violation rate, safe-margin violation, and overlap rate.

**Text:** exact match, character error rate, word error rate, missing/extra character rate, line overflow, and human legibility rating, separately for each field.

**Visual quality:** blinded human pairwise preference for overall quality, brand fidelity, product fidelity, layout, and readability. Aesthetic metrics are secondary.

**Operational:** latency, peak VRAM, parameter count, trainable parameter count, GPU-hours, cost per creative, failure rate, and manual correction time.

Report metric definitions, encoders, revisions, preprocessing, hard-negative construction, sample sizes, confidence intervals, and failed generations. Use brand/product/source-group cluster bootstrap aligned with the claim. Use paired comparisons on identical prompts/queries. Correct confirmatory multiple comparisons (e.g. Holm). Report mean, SD, 95% CI, effect sizes, and per-brand results. Do not cherry-pick seeds.

## 9. Experimental programme

- E0 Data integrity: rights/provenance audit, duplicate grouping, identity adjudication, annotation agreement, split capacity.
- E1 Planner: class-prior baseline, image/text-only, brand-only, brand+product, full planner; 1/3/5-shot and multi-seed runs.
- E2 Renderer smoke: one batch, finite loss, gradient checks, optimizer coverage, checkpoint reload, inference parity.
- E3 Core generation: B0-B4 and full BACAG on frozen test set with identical settings.
- E4 Compositor study: diffusion-only text, deterministic exact text, hybrid; exact text and readability.
- E5 Ablations: remove one modality/objective/control at a time; verify path is disabled.
- E6 Generalization: base-brand and held-out-brand support; 1/3/5 shots; unseen category only if data support it.
- E7 Human study: randomized blind pairwise comparisons, balanced method order, predeclared questions, sample-size rationale, inter-rater agreement. Resolve ethics/IRB requirements before collecting human-subject data.
- E8 Robustness/efficiency: prompt perturbations, missing optional logo, long copy, unusual aspect ratios, occlusion, low-resolution product references, latency and VRAM.

## 10. Full prototype scope

1. Campaign creation and brand-kit selection.
2. Upload/select brand references; show reference diversity and product identities.
3. Upload/select exact product asset and optional logo; preview cutout.
4. Structured brief editor for headline, body, price, CTA, scene prompt, tone, audience, aspect ratio.
5. Layout planner with editable boxes, alignment, hierarchy, safe margins, and warnings.
6. Generate multiple candidate backgrounds with reproducible seed and model/config metadata.
7. Deterministic compositor places product/logo/copy; user edits font, size, alignment, color, and spacing.
8. Validator reports exact-copy pass/fail, clipping, overlap, missing assets, product-preservation diagnostics, and brand similarity proxy.
9. Export PNG/PDF and editable project JSON, asset manifest, and provenance.
10. Human approval/version history; never imply legal trademark approval or automatic brand-policy compliance.

## 11. Publication and evidence policy

Primary endpoints must be declared before test evaluation. Recommended co-primary outcomes are product identity retrieval/recognition and exact text match; key secondary outcomes are brand consistency, layout adherence, and blinded overall preference. Do not collapse all outcomes into one cherry-picked score.

For every reported result archive data/split hashes, annotation version, code commit, model revisions, config, seed, checkpoint hash, raw predictions, generated images, evaluator version, failed cases, bootstrap samples, and analysis script.

A result is not paper-ready merely because a script runs. A full result requires valid data, actual GPU execution, fair baselines, independent test evaluation, uncertainty estimates, and inspectable artifacts.

## 12. Current versus proposed status

**Existing engineering:** split/reference contracts, product crop provenance checks, seven-class planner, masked unknown labels, planner evaluation/bootstrap tooling, renderer notebook contracts, identity review pipeline, and a newly added deterministic Pillow compositor for exact supplied copy and product/logo assets. The compositor has dedicated regression tests in the current CI run.

**Still required for the stronger target method:** complete gold product identities and semantic annotations; verify scene/copy provenance; implement and test true spatial-control path; integrate the compositor with renderer inference and the interactive editor; validate product cutout/harmonization; run GPU smoke and multi-seed experiments; reproduce fair baselines; run blinded human evaluation; archive raw artifacts.

No numerical performance improvement is claimed by this proposal.
