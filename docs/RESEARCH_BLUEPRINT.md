# BACAG: Research Blueprint

## 1. Research objective

BACAG investigates few-shot, brand-conditioned advertising creative generation under explicit product, layout, and copy constraints. The research question is not simply whether a diffusion model can create attractive advertisements. It is whether a system can generate coherent creatives for a brand with limited references while preserving the supplied product, respecting a semantic layout specification, and rendering requested copy legibly.

**Working title (provisional):** BACAG: Few-Shot Brand-Conditioned Advertising Generation with Explicit Semantic Layout and Identity Constraints

The title and claims must be revised after implementation and literature comparison.

## 2. Research questions and hypotheses

- **RQ1 — Brand generalization:** Does few-shot brand conditioning improve brand-style consistency on brands excluded from training?
- **RQ2 — Product preservation:** Does explicit product conditioning reduce changes to product identity and appearance?
- **RQ3 — Layout control:** Does conditioning the renderer on predicted semantic regions improve placement of product, headline, logo, and CTA?
- **RQ4 — Copy fidelity:** Does explicit text-region and copy conditioning improve exact text rendering?
- **RQ5 — Component contribution:** Which conditioning components produce measurable gains, and what trade-offs do they introduce?

Pre-registered hypotheses:
- H1: The full system improves brand-consistency metrics over the strongest reproducible baseline on brand-disjoint test brands.
- H2: Product-reference conditioning improves product similarity without unacceptable loss of visual quality.
- H3: Explicit semantic layout conditioning improves region-level layout adherence over scene-prompt-only rendering.
- H4: Copy-aware conditioning improves OCR fidelity over prompt-only generation.
- H5: Removing a component causes a measurable degradation in its targeted metric.

These are hypotheses, not established results.

## 3. Proposed system specification

The methodology figure and implementation must describe the same executable pipeline.

### Inputs
1. One or more brand-reference images (few-shot: 1, 3, or 5).
2. A product image that must remain recognizable.
3. Exact ad copy, separated into headline, supporting text, and CTA when available.
4. Optional logo asset.
5. Scene/style prompt and output aspect ratio.

### Stage A — Data and reference encoding
- Normalize image sizes, color space, and metadata consistently.
- Encode brand references into a brand representation.
- Encode the product image separately; do not conflate product identity with brand style.
- Keep exact requested copy as structured text, not only a natural-language prompt.
- Record whether logo and text are supplied assets or generated content.

### Stage B — Semantic layout planning
Predict normalized bounding boxes and semantic labels for product, headline, supporting text, logo, and CTA. Each region includes confidence and an optional/visibility state.
- Enforce valid coordinates and non-negative box sizes.
- Use one coordinate convention: normalized [0, 1], x/y/width/height.
- Preserve an explicit absent state for optional regions.
- Evaluate the planner separately from the renderer.

### Stage C — Conditioning fusion
Fuse brand representation, product representation, semantic layout, exact copy representation, optional logo representation, and scene prompt. Keep modalities identifiable so ablations can remove one condition without accidentally removing another.

### Stage D — Identity-aware rendering
The renderer must receive the same conditioning modalities during training and inference. Predicted layout boxes must actually influence spatial generation (for example through region masks, spatial tokens, or a validated spatial control mechanism); computing boxes and logging them is not layout conditioning.
- Measure product preservation and brand consistency independently.
- If a pretrained diffusion model is frozen, train only explicitly selected adapters/modules and document them.
- For losses computed from rendered images, verify gradients reach intended trainable parameters. PIL conversion or detached tensors must not appear in a claimed differentiable path.
- If exact typography cannot be guaranteed by the generator, use a separately evaluated text-rendering/compositing stage and describe it honestly.

## 4. Dataset strategy and governance

Create a versioned manifest for every source dataset with source URL, version/date, license, allowed use, image count, brand count, taxonomy fields, annotation format, checksums, and preprocessing steps.

Potential sources already present or referenced:
- MAdVerse: useful for advertising imagery and hierarchical category/subcategory/brand analysis. Verify current license and permitted use before downloading, redistributing, or using images in released artifacts.
- CGL: potentially useful for layout pretraining; verify split definitions, annotation semantics, and license.
- VintageRed and PinkVector: project-specific archives. They must be provided locally or through documented download instructions; a clean checkout must not silently assume they exist.
- CreatiDesign: use only under its dataset/model terms and ensure benchmark protocol compatibility.

Do not use test images or annotations in training, feature-bank construction, prompt selection, checkpoint selection, or hyperparameter tuning.

### Annotation protocol
The existing small hand-curated annotation JSON is a pilot asset, not a sufficient benchmark.
- Define a written guide for product, logo, headline, body text, CTA, and decorative regions.
- Use two independent annotators for a representative subset.
- Report inter-annotator agreement and adjudication.
- Treat saliency- and OCR-derived boxes as noisy proposals, not ground truth.
- Report missing, ambiguous, and overlapping regions.
- Keep a held-out manually checked evaluation subset.

### Splits
Primary evaluation must be brand-disjoint. No image from a test brand may appear in training, validation, feature-bank construction, or model selection.
Report:
1. Seen-brand test split (diagnostic only).
2. Unseen-brand split within seen product categories/subcategories.
3. Unseen-subcategory split, if data support it.
4. Unseen-category split, if data support it.
5. Few-shot reference counts of 1, 3, and 5 per test brand.

Save split assignment as a versioned file and reuse it for all methods. If too few brands exist for stable estimates, report the limitation and use repeated group splits rather than claiming broad generalization.

## 5. Baselines

All baselines receive the same test inputs, reference images, prompts, output resolution, sampling budget, and evaluation procedure wherever applicable. Report compute and model-version differences.

Minimum baseline matrix:
1. **Prompt-only diffusion:** scene prompt and ad copy, without brand or product reference conditioning.
2. **Product-reference baseline:** pretrained image-reference/IP-Adapter-style conditioning with the product image, without proposed semantic layout.
3. **Brand-reference baseline:** image-reference conditioning from brand examples, without explicit product/layout/copy fusion.
4. **Layout-conditioned baseline:** reproducible layout-to-image or ControlNet-style baseline using the same semantic boxes.
5. **Closest task-specific published baseline:** reproduce the most comparable available method (including BrandFusion, Uni-AdGen, MIMO, or CreatiDesign where code, weights, data, and terms permit). If reproduction is impossible, state why and do not label an informal comparison as reproduced.
6. **BACAG full model:** only after all components are implemented and verified.

Do not compare paper-reported numbers from a different dataset or protocol as directly comparable. Separate reproduced results from numbers quoted from prior work.

## 6. Evaluation

Report metric definitions, implementation versions, and failure cases.

### Brand consistency
Use a suitable visual embedding similarity between generated creatives and held-out brand references. Report encoder, preprocessing, aggregation, and calibration. Embedding similarity is a proxy, not proof of brand identity.

### Product identity and preservation
Use product-region similarity and, where possible, region-cropped feature similarity against the supplied product. Report crop quality and cases where the product is occluded, distorted, or replaced.

### Layout adherence
Evaluate predicted/generated region boxes against manually checked target boxes using IoU, center/size error, and a defined region-wise matching rule. "Any saliency region detected" is not layout accuracy.

### Text fidelity
Report OCR exact-match rate, character error rate, and word error rate separately for headline, supporting copy, and CTA. Preserve exact target strings and specify OCR engine/version. OCR scores alone do not establish semantic correctness.

### Image quality and human preference
Use distributional image-quality metrics only when sample size and protocol justify them. Conduct blinded human evaluation with a fixed rubric for visual quality, brand match, product preservation, layout adherence, and text correctness. Report annotator count, randomization, and agreement.

### Efficiency
Report generation time, peak GPU memory, hardware, precision, diffusion steps, and preprocessing time.

## 7. Ablations

At minimum:
- Remove brand conditioning.
- Remove product conditioning.
- Remove semantic layout conditioning.
- Remove copy-aware conditioning.
- Remove optional logo conditioning (where logo input is present).
- Replace predicted layout with ground-truth layout (upper-bound diagnostic).
- Replace proposed fusion with simple concatenation or the strongest simple fusion baseline.
- Vary reference count (1/3/5).
- Compare prompt-only versus structured copy input.

An ablation must genuinely disable the named component. Do not replace a missing metric with zero or leave the component active through another path. Keep other settings fixed.

## 8. Statistical protocol

- Use fixed split files and deterministic seeds where supported.
- Evaluate multiple independently sampled generations per test input; disclose the number.
- Report mean and standard deviation or confidence intervals at the correct unit of analysis.
- Bootstrap at brand level for brand-generalization claims; do not treat multiple images from one brand as independent brands.
- Use paired tests when methods share test inputs and generation seeds. State test, effect size, confidence interval, and multiple-comparison correction.
- Keep validation separate from final test.
- Release per-example predictions, metric outputs, and failure-case grids where licenses allow.

## 9. Reproducibility and release checklist

- [ ] Exact environment and dependency lock.
- [ ] Dataset manifest, license notes, and checksums.
- [ ] Public split files and random seeds.
- [ ] Data validation and annotation audit scripts.
- [ ] Training and inference scripts with matching conditioning.
- [ ] Baseline configurations and documented exclusions.
- [ ] Metric implementations and unit tests.
- [ ] Checkpoints or documented checkpoint acquisition.
- [ ] Hardware, runtime, and memory logs.
- [ ] Per-example evaluation outputs.
- [ ] Limitations, known failures, and model/data licenses.
- [ ] Clean-checkout smoke test that does not require private local archives.

## 10. Claim discipline

Do not claim state-of-the-art, statistically significant improvement, unseen-brand generalization, exact text rendering, or identity preservation until the corresponding experiment has been run on the fixed held-out protocol. Report negative and mixed results. Distinguish implemented components, planned components, and exploratory analyses.
