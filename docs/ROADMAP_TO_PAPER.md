# Roadmap from the current repository to a defensible paper

**Principle.** A strong paper here means claims backed by matched, reproducible runs on curated data. Each step below has an owner (CPU work by the assistant, Kaggle GPU work, or human work by the author or collaborators), and a gate that must pass before the next step starts. No step produces numbers until its gate passes.

## Phase A. CPU work (done or in progress in the repository)

| Item | Status | Evidence |
|---|---|---|
| Traceability of every proposal claim | done | `docs/PROPOSAL_TRACEABILITY.md` |
| Literature check for novelty claims | done (not exhaustive) | `docs/LITERATURE_CHECK.md`, `docs/N1_FINAL_WORDING.md` |
| Citation check of proposal references | partly done | `docs/CITATION_CHECK_2026-12-08.md` |
| Brand, product, layout metrics | done, tested | `scripts/brand_metrics.py` |
| Renderer objectives (identity, brand, layout, text) and joint and sequential plans | done, tested | `scripts/renderer_objectives.py` |
| Renderer training loop, CPU dry run | done, tested. SDXL backend not validated | `scripts/renderer_train.py` |
| Likert statistics (Wilcoxon, brand-clustered ordinal logit) | done, tested | `scripts/analyse_likert_ratings.py` |
| Ordinal mixed-effects model in R | written, not run (R not installed here) | `scripts/r/ordinal_mixed_effects.R` |
| Manuscript: method, objectives and positioning aligned with the above | done | `paper/manuscript_draft.md` section 2.5 and 4.4 |

## Phase B. Human work (cannot be done by the assistant)

| Item | Why it is needed | Gate |
|---|---|---|
| Collect or license the brand and product images (target 10+ brands, with licence status for each) | No curated brand data exists in the repository. The 93 tracked PNGs have unknown rights | `configs` manifest passes `scripts/validate_manifest.py` |
| Assign brand_id, product_id, split_group for each image | Product-disjoint and brand-disjoint splits depend on it. Filenames cannot be used | Source-group audit shows no near-duplicate across splits |
| Annotate semantic boxes and text, with a reviewed yes or no for each class | The validator blocks unreviewed classes. Auto labels are marked unverified | Double annotation on a predeclared subset, agreement reported |
| Run the human rating study with raters, following the protocol | Required for the human-preference and brand-consistency claims | Ratings file passes `analyse_likert_ratings.py` input checks |

## Phase C. Kaggle GPU work (see `docs/KAGGLE_PLAN.md`)

| Item | Gate in |
|---|---|
| GPU smoke test: finite non-zero gradients to each LoRA group, for joint and sequential | after Phase B data is not required for the smoke test, which can use the 28-image pilot |
| Planner training and evaluation on the curated manifest | Phase B annotations complete |
| Renderer training for joint and sequential conditions, seeds 17, 42, 2026 | smoke test passed |
| Baselines (CreatiDesign, PosterMaker, MS-Diffusion, DSD, and BrandFusion if code is public) on identical test items | each baseline's licence and checkpoint checked |
| Generated outputs exported to the evaluation format, then scored | renderer runs complete |

## Phase D. Analysis and writing

| Item | Gate |
|---|---|
| Results report from raw predictions (`scripts/build_results_report.py`) | all Phase C runs complete |
| Paired cluster-aware statistics with Holm correction | results report exists |
| Ordinal mixed-effects model in R, reported next to the clustered alternative | human ratings complete |
| Manuscript results section filled from the report only | every number traces to a file in `results/` |
| Citation check of the final reference list | before submission |

## What the author must decide (these change the paper)

1. D2: renderer backbone (SDXL is the default in this repository).
2. D3: product identity by a trained encoder or by a frozen feature loss (default: frozen feature loss).
3. D4: planner classes (default: seven classes in the repository schema).
4. Whether to include BrandFusion as a baseline, and how to handle its missing public code if that is the case.
5. Which 10 or more brands to use, and their licence basis.

## Honest expectation

Without Phase B, the repository can run its pipeline end to end, but it cannot produce a confirmatory result. With Phase B and the Kaggle runs, the paper can make claims supported by the matched runs. Each claim that fails its test should be reported as a negative result rather than removed.
