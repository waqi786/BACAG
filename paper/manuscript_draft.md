# BACAG manuscript draft (evidence-gated)

> Status: research draft, not submission-ready. Bracketed fields are deliberately unresolved. Do not replace them with guessed values. The method description below is a target specification; it must be reconciled with the final implementation before submission.

# Few-Shot Brand-Conditioned Advertisement Generation with Product Identity and Semantic Layout Constraints

## Abstract

Generating advertisement creatives from a small set of brand references requires more than matching visual style. A useful system must preserve the identity of a referenced product, respect brand-specific visual cues, place semantic elements such as logos and calls to action in appropriate regions, and render legible text. We study BACAG, a framework intended to combine few-shot brand references, product references, semantic layout constraints, and text conditioning for advertisement generation. We formulate evaluation around two settings: composition for brands represented during training and few-shot adaptation to held-out brands. We compare matched conditioning baselines and evaluate brand retrieval, product identity, class-specific layout adherence, text fidelity, human judgments, and inference cost. **[Insert only after confirmatory experiments: dataset scale, principal quantitative findings, uncertainty intervals, and measured contribution.]** The current draft makes no state-of-the-art or generalization claim until those experiments are complete.

## 1. Introduction

Advertisement generation is a constrained visual communication task. Unlike unconstrained text-to-image synthesis, an advertisement must communicate a product and message while preserving brand identity and arranging multiple semantic elements in a coherent hierarchy. A visually appealing image can still fail if it alters the product, omits a logo, places a call to action poorly, or renders incorrect text.

This work investigates whether explicit conditioning on brand references, product references, and semantic layout improves these task-specific properties. We focus on few-shot settings because a new campaign or brand may provide only a small reference collection.

The study is organized around three questions:

1. Does brand-reference conditioning improve brand fidelity over prompt-only and product-only generation?
2. Does explicit semantic layout conditioning improve class-specific placement compared with generation without layout constraints?
3. Does combining brand, product, layout, and text conditions improve the joint fidelity of generated creatives, and what trade-offs does it introduce?

The contributions will be stated narrowly and only after implementation and experiments verify them:
- a reproducible formulation and evaluation protocol for few-shot brand-conditioned advertisement generation;
- a semantic layout representation that distinguishes product, logo, headline, body copy, price, and call-to-action regions;
- a controlled comparison of conditioning components under seen-brand and held-out-brand few-shot protocols;
- an evaluation suite covering brand, product, layout, text, human preference, and efficiency.

## 2. Related Work

### 2.1 Product-centric advertising and poster generation

Product-poster generation has moved beyond generic text-to-image synthesis. PosterMaker explicitly targets product posters that combine a subject, scene, and supplied text; it separates text rendering and scene generation and introduces subject-fidelity feedback \cite{gao2025postermaker}. T-Stars-Poster studies product-centric advertising image design and releases the PITA dataset, whose records include product masks, foreground/background prompts, and graphic/non-graphic layout boxes \cite{chen2025tstars}. These works establish that product fidelity, text rendering, and structured layout are already recognized as central advertising-generation problems. BACAG therefore does not claim to introduce product-poster generation or exact text composition. Its intended distinction is the controlled separation of reusable brand-style evidence from a separate query-product reference, together with a leakage-aware few-shot evaluation protocol. A direct comparison against PosterMaker and T-Stars-Poster/PITA is necessary wherever compatible checkpoints, licenses, and inputs are available.

### 2.2 Personalized and reliable advertising generation

Design Your Ad (Uni-AdGen) jointly generates advertising images and text in a unified autoregressive framework and studies personalization from historical user behaviours; it also introduces PAd1M and a product-background similarity metric \cite{xu2026designyourad}. ReliableAd instead focuses on the availability and quality of generated advertisements: its feedback network, recurrent generation, and feedback-based fine-tuning are designed to reduce unusable outputs, supported by the human-annotated RF1M dataset \cite{du2024reliablead}. These are important contemporary advertising-generation systems and must be discussed as direct task neighbours. Their primary emphasis—user-preference personalization and output availability—differs from BACAG's proposed focus on separating brand style, exact product identity, semantic placement, and supplied copy. That distinction is only meaningful if BACAG evaluates those factors independently rather than relying on a single aesthetic score.

### 2.3 Multi-reference identity and layout-conditioned generation

Reference-conditioned diffusion methods provide relevant building blocks. MS-Diffusion uses grounding tokens and layout guidance to personalize multiple subjects while controlling their spatial regions \cite{wang2025msdiffusion}. EasyRef uses multimodal language-model representations and adapters to aggregate group-image references and capture consistent visual attributes across a reference set \cite{zong2025easyref}. These methods make it inappropriate to claim that multi-reference aggregation or layout-conditioned personalization is novel in isolation. BACAG's research question is narrower: whether product-disjoint brand-style support can be separated from a same-product identity channel, and whether that factorization improves advertisement-specific brand/product/layout/text outcomes under matched 1/3/5-shot and held-out-brand evaluation. EasyRef and MS-Diffusion are therefore relevant external baselines, not merely background citations.

### 2.4 Advertisement datasets and evaluation

MAdVerse contributes a large multilingual advertisement collection organized by a hierarchical taxonomy of categories, subcategories, and fine-grained brand labels \cite{sagar2024madverse}. Its taxonomy is useful for source discovery and brand-level grouping, but its source metadata does not by itself provide stable within-brand product identities or verified semantic layout annotations. PITA offers more direct product-mask and layout supervision, while RF1M supplies human feedback for advertisement availability. These datasets serve different claims and should not be merged into one undifferentiated benchmark. BACAG must report provenance, license status, annotation completeness, identity evidence, and split eligibility separately for every source.

### 2.5 Positioning and novelty boundary

The closest work already covers product-poster generation (PosterMaker and T-Stars-Poster), joint/personalized advertising generation (Design Your Ad), advertising reliability feedback (ReliableAd), multi-reference feature aggregation (EasyRef), and layout-guided multi-subject personalization (MS-Diffusion). BrandDiffusion \cite{fong2024branddiffusion} is the direct predecessor and uses per-brand LoRA-DreamBooth with saliency-based placement. BrandFusion \cite{gupta2026brandfusion} already separates brand-style learning from generation, but derives style from marketer text through a vision-language model and evaluates on VLM-labelled data; BACAG must therefore differ by conditioning on visual references and must compare against a text-context condition. CreatiDesign \cite{zhang2026creatidesign} unifies image, layout and text conditions in one diffusion transformer, and Diffusion Self-Distillation \cite{cai2025dsd} provides zero-shot identity customisation without test-time optimisation. OPA \cite{liu2021opa} provides binary placement-plausibility labels, not semantic class boxes, so it cannot train the planner alone. Consequently, the paper must not claim to be the first advertisement generator, first product-preserving generator, first text-rendering method, first multi-reference method, or first layout-guided personalization system.

The defensible contribution, if confirmed experimentally, is an **evaluation-backed factorization of advertisement conditioning**: (i) brand-style references from different products, (ii) a separate same-product reference, (iii) independently supplied copy and scene brief, and (iv) a semantic layout planner, evaluated with strict support/query isolation and claim-specific brand/product/layout/text metrics. The contribution must be supported by a dataset with verified identity labels, an attention-versus-mean aggregation ablation, channel ablations, matched external baselines, held-out-brand results, and uncertainty estimates. If the curated data cannot support product-disjoint brand references or the renderer cannot consume the conditions consistently, narrow the claim rather than presenting the factorization as established.

## 3. Task Formulation

Let a training collection contain advertisements with images and verified semantic annotations. For a query campaign, the system receives:
- a set of product-disjoint brand-style reference images $R_b$;
- a separate product reference image or crop $I_p$ for the query product;
- a creative brief $c$ containing campaign intent and required text;
- a human-curated scene prompt $s$ describing the intended composition;
- semantic layout labels $L$ are available only as training/evaluation supervision; at inference the planner predicts $\\hat L$ from the supplied references, brief, and scene prompt.

The planner predicts layout from independent brand, product, text, and scene-prompt embeddings. The target advertisement image is used only as a supervision target and annotation source, never as a planner conditioning input. The generator produces an image $\\hat I = G(R_b, I_p, c, s, \\hat L)$, where $\\hat L$ is the planner output. Required copy and scene prompts must be prepared independently of the target's visual layout. Until this provenance is established for every evaluation example, target-derived OCR copy or reverse-engineered scene prompts must be reported as oracle conditions rather than evidence of general user-brief understanding. The desired output should preserve brand characteristics, retain the product's visual identity, satisfy semantic spatial constraints, and render required text accurately; exact text rendering remains an empirical requirement, not an assumed capability.

The evaluation distinguishes:
- **Base-brand reference-conditioned evaluation:** target images are held out from gradient training; brand-style references are from the base training pool and have product IDs different from the query. A separate product-reference side channel may intentionally contain another image of the same query product.
- **Held-out-brand few-shot evaluation:** the brand is excluded from base-model training and model selection. Brand-style support images are drawn from a separately declared support pool and have product IDs disjoint from the query. A query-specific same-product reference, when available, is supplied as a separate side channel and is not counted among the $k \\in \\{1,3,5\\}$ brand-style shots. Support images never enter gradient-based training.

## 4. Method

### 4.1 Reference encoding

The protocol evaluates $k \\in \\{1,3,5\\}$ product-disjoint
brand-style references per query, sampled from the support-only pool matching the target partition; validation/test support images are never used during training. A frozen CLIP backbone extracts image features. A learned permutation-invariant set encoder applies self-attention without positional embeddings and a learned query-pooling operation to aggregate the unordered brand-reference set; the arithmetic-mean aggregator remains a matched baseline. The set encoder and feature adapters are trained with the planner. The separate same-product reference is encoded independently.
The 1/3/5-shot set-aggregation code path is implemented; permutation-invariance and gradient-flow unit tests are required, and its empirical behavior remains unverified until GPU smoke tests and multi-seed runs complete. A product encoder maps the separate same-product
reference image to $z_p$. A scene-text encoder maps the human-curated scene prompt
and required ad copy to separate embeddings. The current prototype uses
target-associated OCR text as a copy-condition proxy; this must be labelled an
oracle-copy setting unless the copy is independently supplied as part of the
campaign brief. Neither encoder receives the target advertisement image as a
conditioning input. Encoders used as evaluation metrics must be independent of
the trainable encoders wherever possible.

### 4.2 Semantic layout representation

Represent each region as a class label and normalized box $(x_1,y_1,x_2,y_2)$. The planner predicts one box and one presence logit per semantic class, conditioned on brand, product, required text, and human-curated scene prompt; it never receives the target image. The presence objective uses masked binary cross-entropy: boxed classes are positive, explicitly reviewed absent classes are negative, and unreviewed classes are ignored. Layout labels must come from verified semantic annotation, not saliency heuristics or unverified OCR-box size rules.

### 4.3 Conditioning and rendering

The renderer must receive the same semantic conditions during training and inference. The implementation must document exactly where brand, product, layout, and text representations enter the denoising network. All trainable modules claimed to be optimized must be included in the optimizer. The GPU smoke procedure independently measures gradients from diffusion, product-identity, and brand-identity objectives and rejects non-finite or zero gradient norms before proceeding.

### 4.4 Training objectives

The implemented objectives are trained in two stages, not as one unverified joint loss. The semantic planner is trained with a masked box/presence objective:
\[
\mathcal L_{planner}=\lambda_{box}\mathcal L_{box}
+\lambda_{presence}\mathcal L_{presence}.
\]
The renderer currently uses:
\[
\mathcal L_{renderer}=\lambda_{diff}\mathcal L_{diff}
+\lambda_{product}\mathcal L_{product}
+\lambda_{brand}\mathcal L_{brand}.
\]
Predicted semantic layout and text are supplied as conditioning inputs. A differentiable layout term (soft IoU on cross-attention maps for each layout class) and a text term (CTC loss from a frozen OCR recogniser on the decoded preview) are implemented as code and unit-tested on CPU, with the joint objective \(\mathcal L_{joint}=\sum_{t\in\{id,brand,layout,text\}}\lambda_t\mathcal L_t\) and a sequential schedule that optimises the same four terms one stage at a time. These terms are not yet validated on a GPU. Do not report results for \(\mathcal L_{layout}\) or \(\mathcal L_{text}\), or for the joint-versus-sequential comparison, until the GPU smoke test shows finite non-zero gradients to the intended LoRA groups and the matched runs are complete. OCR on rendered output remains an evaluation diagnostic in every case.

## 5. Experimental Setup

### 5.1 Data and annotation

**Data statement (draft, to be finalised with the authors' institution).** The brand advertisement images used for development were collected by the authors from publicly accessible web sources, namely search-engine image results and the public web pages on which brands and advertisers publish their advertisements. These images are third-party copyrighted works and carry brand trademarks. No licence or permission was obtained for them. The images are used only for internal development and debugging. They are not redistributed, are not released with this paper or its code, and are not used to report any result in the paper. Any result reported in the paper uses either (i) brand material for which written permission is obtained, (ii) a licensed or public-domain source whose terms allow research use, or (iii) fictional brands created by the authors. The authors will provide the exact status of each source before publication. Research use is stated as the purpose of the work and is not offered as a legal basis for redistribution.

Describe each source dataset, license, filtering, duplicate handling, brand/product counts, annotation process, and exclusion reasons. Report a table of counts by brand, products, images, and semantic classes. The MAdVerse Advert Gallery archive has now been source-audited: all 1,947 metadata records match one valid image file, with zero missing, ambiguous, or corrupt images. SHA-256 identifies 1,940 unique byte contents and seven exact duplicate pairs. The source hierarchy contains 165 leaf-label groups across 11 categories and 36 subcategories; these labels are not yet normalized into corporate brands and product lines. The metadata does not provide stable within-brand product IDs. An image-count-only feasibility audit finds 143/165 leaf groups with at least two images, 115/165 with at least four, and 96/165 with at least six; these are arithmetic ceilings, not valid product-disjoint few-shot episodes. The corpus is therefore an integrity-verified source collection, not yet a product-disjoint or semantic-layout benchmark. Semantic region annotations and product identity labels remain pending human review.

### 5.2 Splits

Publish immutable split manifests. Keep near-duplicate source groups in one partition. Enforce product-disjoint
brand-style support/query identities, while documenting the separate
same-product reference channel as intentional query conditioning. For held-out-
brand few-shot evaluation, exclude held-out brands from base training and
hyperparameter selection; sample support references separately from query
examples. Publish separate counts for brand-style support images and
query-specific product references.

### 5.3 Baselines

Evaluate prompt-only, product-only, brand-only, brand+product, layout-only, and full BACAG under matched prompts, references, resolution, inference steps, and test items. Add relevant published baselines only when their official code and checkpoints can be run reproducibly.

### 5.4 Metrics

Report brand retrieval/consistency, product retrieval/identity, per-class layout IoU and center error, class-wise presence precision/recall/F1 at a predeclared presence threshold and IoU threshold, OCR exact match/CER/WER, blinded human judgments, latency, peak memory, and failure rate. Compute layout/presence 95% bootstrap intervals by resampling the independent unit matching the claim: image, product/source group, or brand. Unknown/unreviewed classes are excluded. Report every metric independently; avoid an arbitrary composite score.

### 5.5 Statistical analysis

Use paired comparisons on identical query IDs and require complete baseline/candidate pairs. Report sample counts, cluster-level mean paired improvement, standard deviation, 95% cluster-bootstrap confidence intervals, paired sign-flip permutation p-values, effect sizes, and Holm-adjusted p-values. Resample at the independent brand, product, or source-group level matching the claim. Pre-register primary outcomes, metric directions, and the multiplicity-correction family. The repository contains scripts for per-creative OCR/retrieval metric export and paired cluster-aware inference; these tools do not themselves constitute model results.

## 6. Results

**Not populated.** Insert results only from fresh confirmatory runs with raw predictions, logs, split manifests, and configs archived. Historical notebook outputs are exploratory and are not valid final results.

### 6.1 Main comparison

| Method | Brand metric | Product metric | Layout mIoU | OCR metric | Human preference | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Prompt-only | pending | pending | pending | pending | pending | pending |
| Product-only | pending | pending | pending | pending | pending | pending |
| Brand-only | pending | pending | pending | pending | pending | pending |
| Brand + product | pending | pending | pending | pending | pending | pending |
| Layout-only | pending | pending | pending | pending | pending | pending |
| Full BACAG | pending | pending | pending | pending | pending | pending |

### 6.2 Few-shot results

Report 1/3/5-shot performance per held-out brand and macro-average with confidence intervals. Mark unsupported conditions as not evaluable.

### 6.3 Ablations

Train each ablation from scratch under identical data splits and budgets. Do not replace disabled metrics with zero or average incomparable metrics.

### 6.4 Qualitative analysis

Show fixed test examples, all baseline outputs, and failure cases. Include product deformation, brand drift, incorrect text, missing elements, and layout violations rather than selecting only favorable samples.

## 7. Limitations and Ethics

Discuss dataset coverage, brand imbalance, copyright and trademark permissions, product representation, text-rendering failures, compute requirements, and the risk of misleading commercial creatives. The current planner predicts one region per semantic class and therefore does not represent multiple products, logos, or text blocks of the same class; either narrow the benchmark to examples satisfying this assumption or replace the head with a variable-size set predictor. The current copy input may be target-derived OCR and must be reported as an oracle-copy condition unless independently authored. The repository now includes a deterministic Pillow-based post-render compositor that places supplied product/logo assets and renders supplied copy into specified regions. This compositor is an engineering component, not a learned diffusion text renderer: copy-input preservation is not equivalent to OCR-confirmed legibility, and the compositor has not yet been integrated into or evaluated as part of the diffusion renderer. No explicit differentiable renderer text-fidelity loss is currently claimed. The same-product reference channel means the task is reference-conditioned product preservation, not product-unseen generalization. Product-reference crops are generated only from adjudicated semantic product boxes; examples with multiple product instances or no verified product region are not eligible under the current one-box protocol. Frozen global CLIP similarity is only a diagnostic and cannot establish fine-grained product identity. Clarify that brand similarity does not establish legal authorization to use a trademark.

## 8. Conclusion

Write this section after confirmatory results. State only the findings supported by the experiments and describe the remaining limitations.

## Reproducibility checklist

- [ ] Dataset provenance and licenses documented
- [ ] Semantic annotations checked by independent annotators
- [ ] Product/near-duplicate leakage prevented
- [ ] Seen-brand and held-out-brand splits frozen
- [ ] Conditioning pathways verified in training and inference
- [ ] Gradient-flow and optimizer-membership tests pass
- [ ] All baselines run on identical test items
- [ ] Raw predictions and generated outputs archived
- [ ] Confidence intervals and paired tests reproduced
- [ ] Human-evaluation protocol and anonymized results archived
- [ ] Deterministic compositor integration and OCR-on-rendered-output evaluation verified
- [ ] Per-query OCR/retrieval metrics and paired cluster-aware analysis regenerated from raw predictions
- [ ] Environment, commands, checkpoints, and seeds documented
