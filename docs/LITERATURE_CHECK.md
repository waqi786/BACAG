# BACAG literature check for novelty claims (2026-12-08)

**Scope and limits.** This check used web search on 2026-12-08. It is not an exhaustive systematic review. It covered the closest work to each candidate claim in `docs/NOVELTY_CLAIMS.md`. Before submission, run a full search with the citation-check workflow and record every venue and year here again.

**Verdict key.** `overlaps` means prior work makes the claim weaker and it must be narrowed. `narrowed` means the claim survives only in the form stated below. `open` means no close prior work was found in this search.

---

## N1. Brand identity as a separate conditioning signal, no per-brand fine-tuning

**Verdict: overlaps. Narrow the claim.**

- **BrandFusion (Gupta et al., WACV 2026, Adobe and Monash).** It "decouples brand style learning from image generation". A Brand-aware VLM (BrandVLM) predicts brand style characteristics and visual embeddings from marketer-provided context. A Brand-aware diffusion model (BrandDM) generates images conditioned on those embeddings. It states that it avoids "separate fine-tuning for each brand". This is the closest prior work and it directly covers the separation of brand style from generation.
- **From Pixels to Context (Chung and Na, ICCV Workshops 2025).** Few-shot adaptation for advertising with a context-based data selection step (DCD-Pipeline) and a dual-branch attention (DBA-Attention) that separates generalisation from personalisation. It is close to the few-shot advertising setting.
- **BrandDiffusion (Fong and See, 2024).** Per-brand LoRA-DreamBooth. The proposal already treats this as the baseline.

**Narrowed claim.** BrandFusion derives brand style from marketer text context through a VLM. BACAG conditions on 1 to 5 visual brand references and a separate same-product crop. The claim must be stated as: "a visual, reference-conditioned brand embedding, with the brand channel kept separate from the product channel, evaluated with brand-disjoint and product-disjoint splits". BrandFusion must be compared directly, or it must be explained why it is not a usable baseline (its code and checkpoints may not be public).

---

## N2. Brand-conditioned semantic layout planning with design hierarchy

**Verdict: overlaps. Narrow the claim.**

- **Planning and Rendering (Li et al., arXiv 2312.08822, later version 2024).** Product poster generation with a layout planner followed by a diffusion renderer. It is the closest work on planning before rendering.
- **iPoster (Zhou et al., CHI EA 2026).** Content-aware, graph-enhanced diffusion for poster layout with user constraints. Layout only, no product identity.
- **PosterLayout and the broader poster layout literature.** Content-aware layout benchmarks.
- **Think Before Placement (Qin et al., ECCV 2024) and HopNet (Poska et al., CVPR Workshops 2025).** From the proposal. Object placement, not brand-conditioned.

**Narrowed claim.** A planner that is conditioned on brand references and that predicts a hierarchy-aware set of advertising elements (product, headline, logo, CTA, body, price) can be compared with a brand-free planner (P5) on the same data. The claim is about the brand condition, not about planning as such.

---

## N3. Joint versus sequential optimisation of brand, product, layout and text

**Verdict: open in this search. Keep, but verify.**

- Planning and Rendering is a sequential pipeline (plan, then render). It does not compare against a joint objective, as far as the snippets show.
- No work was found in this search that compares a joint objective against a stage-by-stage pipeline with identical inputs for brand, product, layout and text together.
- Joint multi-condition training is present in CreatiDesign (ICLR 2026), which trains one model on several conditions at once. CreatiDesign does not compare joint against sequential training on the same four objectives, as far as the snippets show.

**Risk.** Joint training in CreatiDesign is a related idea. The novelty is only the controlled comparison, so the paper must state it as a controlled comparison and not as a new architecture.

---

## N4. Product identity and brand consistency as separate constraints

**Verdict: narrowed.**

- **PosterMaker (Gao et al., CVPR 2025).** Subject fidelity and accurate text rendering in product posters.
- **RefAdGen (2025).** Decoupled design: product mask injected at the U-Net input and an attention fusion module for product features. It targets product detail preservation.
- **Design Your Ad (Uni-AdGen, PAd1M, May 2026).** Introduces a Product Background Similarity metric for personalised advertising images.
- **CreatiDesign (ICLR 2026).** Brand style is one conditioning image among several. Product and brand are not scored separately.

**Narrowed claim.** Product identity and brand consistency are measured and optimised as two separate factors on the same outputs, with a correlation analysis that shows whether they trade off. Measuring them separately is not new. Showing the trade-off on a controlled benchmark is the claim.

---

## N5. Reference-conditioned split protocol with product-disjoint targets and support pools

**Verdict: open in this search.** No prior advertising benchmark with this exact support-pool and product-disjoint protocol was found. This is an engineering contribution. It is useful for defence, but it is not a headline novelty. Describe it as a protocol, not as a discovery.

---

## Other work found in this search (for the related-work section)

- **CreatiDesign (Zhang et al., ICLR 2026).** Confirmed venue. Built on an MM-DiT base (the arXiv v1 summary mentions FLUX.1-dev). It introduces a 400K-sample dataset with multi-condition annotations, which the proposal's claim matches. The proposal's description of it as "DiT-based" is correct.
- **PosterMaker (CVPR 2025).** Confirmed venue, arXiv 2504.06632.
- **DreamPoster (arXiv 2507.04218).** Unified image-conditioned poster design with a constructed dataset.
- **AutoPP (AAAI 2026).** Automated product poster generation and optimisation.
- **SimplePoster (arXiv 2605.08784, May 2026).** Layout-aware text placement in a DiT without a layout encoder. Relevant to the text claim.
- **PosterVerse (AAAI 2026).** Full-workflow poster generation with HTML typography.
- **Diffusion Self-Distillation (Cai et al., CVPR 2025).** Confirmed venue. The abstract states it works "without requiring test-time optimization" and "without any additional inference-stage training". The proposal's "training-free" wording should be changed to match this sentence.

## Update (full text read, 2026-12-08)

- **BrandFusion (WACV 2026)** full method: BrandVLM uses marketer text only and no reference images. It predicts a verbalised style and a CLIP embedding, and BrandDM is conditioned on them. Data are about 246K images from 183 brands, labelled by a VLM. It is evaluated on 50 seen and 26 unseen brands, and its unseen-brand generalisation uses sector-level visual patterns. See `docs/N1_FINAL_WORDING.md`.
- **From Pixels to Context (ICCV Workshops 2025)**: only the abstract was readable. The full text was not retrieved, so its metrics and baselines are unknown.

## Required actions before writing "novel" anywhere

1. Read BrandFusion (WACV 2026) fully and decide whether to include it as a baseline.
2. Read From Pixels to Context (ICCV Workshops 2025) fully and record its metrics.
3. Read Planning and Rendering (P&R) and iPoster to define the planner difference precisely.
4. Run the citation-check workflow on every reference in the proposal, including the HopNet venue and the PosterMaker venue.
5. Repeat this search in one month. This area changes fast: four of the eight papers above appeared in 2026.
