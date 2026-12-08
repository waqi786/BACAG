# BACAG proposal traceability and defence audit

**Purpose.** This document maps every element of the uploaded BACAG proposal documents onto the repository. For each element it records what exists in code, what is only described, what contradicts another document, and what evidence is needed before the paper can claim it. It contains no measured results. Numbers come only from confirmatory runs that follow `docs/RUN_ON_GPU.md`.

**Sources audited (uploaded 2026-12-08).**

- `7fdce67d-BACAG_Research_Proposal.docx` (full research proposal, 21 sections)
- `740bc8e7-BACAG_Proposal.pdf` (short proposal, same content as the docx below)
- `3f99387d-BACAG_Proposal.docx` (short proposal with dataset links and simple-language summary)
- `c6c6a8ff-methedology_dig..pptx` (methodology diagram, 8 numbered stages)
- `Brand_Diffusion.pdf` (BrandDiffusion, Fong and See, 2024; checked text against the claims below)

**Status vocabulary.**

- `implemented`: code exists and has tests. It still needs data and a GPU run before any claim.
- `partial`: some code exists, but a required part is missing.
- `described only`: appears in a proposal document, with no code.
- `blocked`: needs human curation, rights clearance, or external checkpoints.

---

## 1. BrandDiffusion facts used in the proposal (verified against the paper text)

| Claim in the proposal | Paper text | Status |
|---|---|---|
| Per-brand LoRA-DreamBooth on a 20-40 image set | Paper describes a 20-40 image style set for fine-tuning | Supported |
| Two style sets of 29 images each | Paper says "fixing |I_train| = 29 for fairness" for VintageRed and PinkVector | Supported |
| VintageRed 50 images, PinkVector 43 images (93 total) | Not in the paper. The repo tracks 51 or 50 VintageRed PNGs and 43 PinkVector PNGs. The paper's training sets are 29 each | **Discrepancy D1** |
| User study with 7 marketing professionals and 35 general volunteers, 5-point Likert | Paper: Group A has 7 marketing professionals, Group B has 35 volunteers, 5-point Likert | Supported |
| CLIP and LAION aesthetic are the evaluation metrics | Paper uses CLIP score and LAION Aesthetic Scorer V2 | Supported |
| Text colour chosen by perceived luminance | Paper uses perceived luminance with threshold 60 | Supported |
| Placement complaints from experts | Paper reports marketing professionals commenting on placement | Supported, but wording should quote the paper's own qualitative comments only |
| No official code is released | Not stated in the paper text. The proposal says "I checked" | Unverified. Keep as a stated check and verify again before submission |

---

## 2. Element-by-element traceability

| # | Proposal element | Repository evidence | Status | Evidence still needed |
|---|---|---|---|---|
| 1 | Module 1: Brand Identity Encoder (1-5 references, frozen CLIP backbone, small trainable adapter) | `build_reference_triplets.py`, `build_reference_conditioned_splits.py`, `build_identity_retrieval_predictions.py`. No encoder training code | partial | Adapter definition, contrastive loss, training script, held-out retrieval evaluation |
| 2 | Five brand aspects (style, colour, composition, typography, motifs) | None. Only described in the proposal and the pptx | described only | A measurable proxy for each aspect, or a decision to drop the five-way split (see D7) |
| 3 | Module 2: Brand-Aware Layout Planner, small transformer, boxes for product, headline, logo, CTA | `train_semantic_layout_planner.py`, `predict_semantic_layout.py`, `run_planner_seeds.py`, `evaluate_boxes.py` | implemented (pending data) | Verified annotations and curated manifest. Class list differs (see D4) |
| 4 | Brand conditioning of the planner (brand vs no brand) | Planner matrix P0-P7 in `docs/ADVANCED_EXPERIMENT_MATRIX.md` | partial | Brand embedding input is not yet implemented in the planner. Only the matrix row exists |
| 5 | Module 3: Renderer, frozen SDXL + ControlNet + IP-Adapter, LoRA layers only | `run_renderer_seeds.py`, `run_compositor.py`, `RENDERER_ARCHITECTURE.md`, `hpc/run_full_pipeline.sbatch` | partial | Renderer outputs are not exported to the `evaluate_creatives.py` format. The pipeline gates the renderer stage on purpose (see `docs/RUN_ON_GPU.md`) |
| 6 | Backbone frozen, only adapters and LoRA trained | Renderer notebook and scripts | partial | Decide the exact trainable parameter count and report it (see D2) |
| 7 | Joint loss: L_identity, L_brand, L_layout, L_text, weighted sum | `scripts/renderer_objectives.py` (cosine, soft IoU, CTC terms; joint objective) with tests. D8 default applied | implemented (loss only) | GPU training loop that uses these terms. Loss weights and tuning protocol |
| 8 | Sequential baseline for joint-vs-sequential experiment (Section 8, ablation A5) | `sequential_plan` and `sequential_objective` in `scripts/renderer_objectives.py`; spec in `configs/bacag_conditions.json` | implemented (plan only) | Stage-by-stage training loop on GPU with identical inputs and metrics |
| 9 | Ablations A1-A7 | Planner ablations P0-P7 and renderer notes in the matrix. The A1-A7 names from the proposal are not mapped | partial | Crosswalk table from A1-A7 to the matrix rows, or rename |
| 10 | Unseen-brand experiment (train on B1-B8, test on B9-B10, 1-5 references per unseen brand) | Brand-disjoint splits in `make_brand_disjoint_splits.py`, `build_grouped_splits.py`, `heldout_support` pool in the split contract | partial | At least 10 curated brands. Currently none are curated |
| 11 | Multi-brand benchmark, at least 10 brands, 1/3/5-shot subsets, held-out references | `build_fewshot_manifest.py`, `audit_madverse_fewshot_capacity.py`, `build_madverse_taxonomy_review.py` | blocked | Human brand and product curation with licence status. MAdVerse has no stable product IDs (see D9) |
| 12 | Own 10-brand image dataset | None | blocked | Collection, rights, and annotation by a human team |
| 13 | Layout dataset OPA | Not referenced anywhere in the repo | missing | Access, licence check, adapter to the seven-class schema |
| 14 | Layout dataset CGL-Dataset | Referenced in 7 files | partial | Confirm licence and schema mapping |
| 15 | Baseline BrandDiffusion (re-implemented from paper) | None | missing | Re-implementation plan and a fidelity check against paper numbers |
| 16 | Baseline CreatiDesign (checkpoint, inference-only) | Mentioned in 5 files | partial | Wrapper that writes outputs in the evaluation format |
| 17 | Baseline PosterMaker | Mentioned in 10 files | partial | Same as above |
| 18 | Baseline MS-Diffusion | Mentioned in 10 files | partial | Same as above |
| 19 | Baseline Diffusion Self-Distillation (Cai et al.) | Mentioned in the proposal only | missing | Wrapper, checkpoint, licence |
| 20 | Baseline Think Before Placement (Qin et al.) | Not referenced in the repo | missing | Official code or a reimplementation with a stated scope |
| 21 | Baseline HopNet (Poska et al.) | Not referenced in the repo | missing | Input and output compatibility check (the proposal already says "where compatible") |
| 22 | Metric: box IoU, centre error | `evaluate_boxes.py` (per class and macro) | implemented | Per-class report on reviewed classes only |
| 23 | Metric: scale error, overlap-violation rate | `evaluate_layout_constraints.py` (check its outputs against the proposal names) | partial | Confirm exact metric names and definitions |
| 24 | Metric: OCR CER and WER | `run_frozen_ocr.py`, `merge_text_into_predictions.py`, `evaluate_creatives.py` | partial | Text-region IoU is not confirmed. Frozen OCR engine must be fixed and reported |
| 25 | Metric: DINO and CLIP product similarity | DINO mentioned in 12 files | partial | Fixed encoder choice and a before/after protocol (see D3) |
| 26 | Metric: brand embedding similarity and separate style, palette, typography scores | `scripts/brand_metrics.py` (palette similarity, brand consistency). Typography score not implemented | partial | Typography score definition |
| 27 | Metric: CLIP prompt relevance and LAION aesthetic (supplementary) | Not verified in this audit | unverified | Confirm scripts before use |
| 28 | Human evaluation, Likert, Wilcoxon signed-rank, mixed-effects or ordinal model | `scripts/analyse_likert_ratings.py` (paired Wilcoxon; ordinal logit with brand-clustered errors). True ordinal mixed-effects model not available in Python | partial | Rater form and protocol. Ordinal mixed-effects model in R (clmm or brms), or accept the clustered alternative and say so |
| 29 | Statistics: paired tests, bootstrap by image, Holm correction | `compare_paired_metrics.py`, `build_results_report.py` | implemented | Brand-clustered intervals for cross-brand claims |
| 30 | Reference-conditioned splits (support pools, product-disjoint targets) | `build_reference_conditioned_splits.py`, `REFERENCE_SPLIT_CONTRACT.md` | implemented | Run on a curated manifest |
| 31 | Pipeline with fail-closed gates | `scripts/run_pipeline.py`, `configs/pipeline.json` | implemented | GPU run with a curated manifest |

---

## 3. Discrepancies to fix before writing the paper

These are contradictions between the uploaded documents, or between a document and the BrandDiffusion paper or the repo. Each one needs a decision.

- **D1. Training-set sizes.** The paper uses 29 images per style. The proposal says 50 and 43. The repo tracks 51 or 50 and 43 files, and the docs disagree with each other. Fix: write the paper's 29-per-style numbers when describing BrandDiffusion. Describe the repo files as a candidate pool with unknown rights.
- **D2. Backbone.** The proposal says SDXL + ControlNet + IP-Adapter. The pptx stage 4 says "Diffusion / DiT Generative Backbone". The research proposal's related-work comparison uses DiT-based CreatiDesign. Decision: SDXL for the renderer. Replace "DiT" in the pptx, or state it explicitly as a comparison only.
- **D3. Product identity mechanism.** The pptx shows a separate "Product Identity Encoder". The research proposal uses a cosine loss on DINO or CLIP features. Decision: either a trained encoder (then it needs training data and a loss) or a frozen feature loss (then drop the encoder box). Use one.
- **D4. Planner classes.** The proposal lists four classes (product, headline, logo, CTA). The repo schema has seven (product, logo, headline, body_copy, price, call_to_action, background). Decision: keep seven and update the proposal, or restrict to four and state why.
- **D5. Brand encoder citation.** Section 6.2 says the contrastive objective follows MS-Diffusion and Diffusion Self-Distillation. MS-Diffusion is a layout-guided personalization method, not a contrastive brand encoder. Reword to "inspired by" and cite the specific idea used.
- **D6. Description of Diffusion Self-Distillation.** Checked on 2026-12-08. The CVPR 2025 abstract says the method works "without requiring test-time optimization", and the paper says it offers customisation "without any additional inference-stage training". The proposal's "training-free" is loose. Replace it with the paper's wording.
- **D7. Five brand aspects.** The proposal calls the five-aspect decomposition a working hypothesis. It has no measurement yet. Either define a proxy for each aspect before the experiment, or mark it as future work.
- **D8. Differentiable losses on a diffusion renderer. Decided (default).** Identity, brand and text terms are computed on the predicted clean latent decoded to a 256 px preview. The layout term uses cross-attention maps, not detected boxes. Frozen encoders are not updated. See the header of `scripts/renderer_objectives.py`. Training cost must still be measured on GPU, and the decision can change after that measurement.
- **D9. MAdVerse brand count.** The proposal says 524 brands (matches `docs/DATASET_SOURCES.md`). The repo audit found 165 source leaf groups and no stable product IDs. The paper must not claim brand or product counts that the audit cannot support.
- **D10. Sequential baseline.** The joint-vs-sequential experiment is the central claim (Section 8 and hypothesis H4). The plan and the joint objective now exist as tested code. The GPU training loop that runs them does not, so H4 still cannot be tested.
- **D12. OPA is not a layout-box dataset.** Element 13 says the planner uses OPA. Per the OPA paper it has binary rationality labels for composite images (73,470 composites per a survey). It has no semantic class boxes. The planner therefore cannot train on OPA alone. Either drop OPA from the plan, or use it only for a placement-plausibility pre-training stage and say so. OPA is also missing from the reference list.
- **D13. HopNet venue.** The proposal says CVPR Workshops (CVEU). Another 2026 paper cites it as CVPR 2025 main conference, pages 6344-6354. Resolve against the CVF index before submission.
- **D11. References to verify.** CreatiDesign's "400K-sample dataset" and "ICLR 2026 poster" claims, HopNet's venue, and the PosterMaker venue must be checked with the citation-check workflow before submission. They are not verified in this audit.

---

## 4. Anticipated reviewer questions and what currently answers them

| Question | Current answer | Gap |
|---|---|---|
| Is the improvement over BrandDiffusion real or only a reimplementation effect? | None. BrandDiffusion has no public code | Need a documented re-implementation and a fidelity check against the paper's reported CLIP and aesthetic numbers |
| Is joint optimisation better than sequential? | Not testable yet | D10 |
| Do the planner's gains come from brand input or from more data? | Matrix P1, P2, P5 defined | No runs. Need matched data for each condition |
| Is product identity preserved, or just the category? | DINO and CLIP similarity are defined | Need same-product references and a fixed encoder (D3) |
| Could results come from leakage between brands or products? | Strong split contract, product-disjoint targets, source-group checks | Need a curated manifest. Currently blocked |
| Are the annotations reliable? | Auto labels are marked unverified. Validator blocks them | Need human annotation with double coverage and agreement reporting |
| Is the 10-brand benchmark large enough? | Proposal says at least 10 brands, 1/3/5-shot | Currently no curated brands |

---

## 5. Blocking items for any paper result

1. A curated manifest (`curated_manifest.csv`) with verified brand, product, split group, licence status, and source hash. This is the first requirement in `docs/ADVANCED_EXPERIMENT_MATRIX.md`.
2. Human annotation with complete class review for each image (`docs/ANNOTATION_GUIDELINES.md`).
3. Decisions D2, D3, D4, D8, and D10 recorded in the proposal.
4. Baseline checkpoints or code, with licences, for CreatiDesign, PosterMaker, MS-Diffusion. A documented reimplementation of BrandDiffusion.
5. A GPU run through `hpc/run_full_pipeline.sbatch`, with its outputs (`results/STATUS.md`, `results/RESULTS.md`) reviewed before any number enters the paper.

Until item 1 and item 2 are complete, the repository can run its pipeline end to end but cannot produce confirmatory results.
