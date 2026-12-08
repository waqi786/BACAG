# BACAG novelty claims and what would falsify them

**Status.** Candidate claims only. None is verified as novel yet. Each claim needs a literature search that covers 2025-2026 work before it is written into the paper. Each claim also names the result that would show it is wrong.

| # | Candidate claim | Closest prior work to check | Falsified if |
|---|---|---|---|
| N1 | Brand identity as an explicit, separate conditioning signal learned from 1-5 references, with no per-brand fine-tuning | BrandDiffusion (per-brand LoRA), CreatiDesign (brand as one image among many), DSD (single-subject identity) | A frozen-backbone brand encoder does not beat prompt-only conditioning on the brand-consistency metrics |
| N2 | Brand-conditioned semantic layout planning with an explicit design hierarchy (product, headline, logo, CTA) | Think Before Placement, HopNet, saliency heuristic in BrandDiffusion | The brand-conditioned planner (P4) does not beat the brand-free planner (P5) on class-wise IoU and hierarchy consistency |
| N3 | Joint optimisation of brand, product, layout and text versus an identical sequential pipeline | Not tested in prior work on brand-aware advertising, to be confirmed by literature search | BACAG-joint is not better than BACAG-sequential on at least two of the four objectives under a paired test with Holm correction |
| N4 | Product identity and brand consistency measured as separate constraints | PosterMaker (subject fidelity), BrandDiffusion (CLIP and aesthetic only) | Product and brand scores are almost perfectly correlated across conditions (report this as a finding if it happens) |
| N5 | A reference-conditioned split protocol with product-disjoint targets and support pools for brand evaluation | Prior personalisation benchmarks mostly use single-subject splits | Leakage check finds a support image or its near-duplicate in a target partition |

**Rules for writing novelty.** Do not use the word "novel" in the paper unless the literature search finds no prior work with the same claim. Each claim must name the result that would disprove it. Negative results are reported as negative results.

## Literature status (2026-12-08)

See `docs/LITERATURE_CHECK.md` for sources and verdicts. In short:
- N1 overlaps with BrandFusion (WACV 2026), which separates brand style learning from generation without per-brand fine-tuning. BACAG must claim visual, reference-conditioned brand embeddings and compare against BrandFusion or explain why it cannot be a baseline.
- N2 overlaps with Planning and Rendering (2024) and iPoster (CHI EA 2026). The claim is narrowed to brand-conditioned planning.
- N3 found no close prior work in this search. Keep it, and state it as a controlled comparison.
- N4 is narrowed. Separate measurement of product and brand already exists (PosterMaker, RefAdGen, CreatiDesign). The claim is the controlled trade-off analysis.
- N5 is an engineering protocol, not a headline claim.
