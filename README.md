# BACAG: Brand-Aware Controllable Advertising Generation

BACAG generates product advertisements that keep three things under control at the same time: brand style (from one to five reference designs), product identity (the product must look like the input photo), and layout plus text (boxes and words must be where and what the plan says). It is designed to go beyond BrandDiffusion (Fong and See, 2024), which fine-tunes one LoRA per brand style and places text and product with heuristics.

## Status (honest)

| Part | Status |
|---|---|
| Synthetic ad generator (fictional brands, exact boxes and text labels) | Implemented and tested |
| CC0 product photos as ad content | Implemented and tested; layout check reports zero violations on the generated sets checked so far |
| Leakage-safe split builder (held-out brands, product-disjoint test) | Implemented and tested |
| License verification (allowlist: CC0, Public Domain Mark, CC-BY with attribution) | Implemented and tested |
| OCR text model (CRNN with CTC) | Trained on Kaggle T4 (synthetic text only) |
| Renderer training: joint and sequential, seeds 17, 42, 2026 | Plumbing runs completed on GPU (exit code 0); training logs only, no evaluation yet |
| Layout term over product, logo, headline and price | Implemented; not yet re-run on GPU |
| Generated-ad evaluation (OCR CER, WER, exact match) | Implemented; waits for the generation step |
| Generation (inference with layout and brand conditioning) | NOT IMPLEMENTED |
| Baselines (BrandDiffusion re-implementation, CreatiDesign, PosterMaker, MS-Diffusion, DSD) | NOT IMPLEMENTED |
| Brand consistency, product identity (DINO and CLIP), aesthetic metrics on generated ads | Partly implemented (`brand_metrics`); not run on generated ads |
| Template layout baseline (CPU, synthetic boxes) | Implemented and run; a lower reference only |
| Cluster-aware statistics (bootstrap CI, exact sign-flip over brands) | Implemented and unit-tested; no paper result yet |
| Human preference sheet (randomised pairs, key kept private) | Implemented; needs generated ads and raters |
| LICA real layouts (CC BY 4.0) | Downloaded in the GPU run; schema printed; parsing not implemented |
| Real-ad evaluation | Not started (see `configs/datasets.yaml`) |
| Human study | Not started |

No paper result exists yet. Every number in the repository is a plumbing check or a training log, and the notebook labels them as such.

## Repository layout

```
BACAG/
  README.md                          this file
  requirements.txt                   Python packages (tested on Kaggle, Python 3.13)
  notebooks/
    BACAG_full_pipeline.ipynb        the single entry point (data, tests, training, evaluation, figures, report)
  configs/
    bacag_conditions.json            experimental conditions: joint, sequential, ablations A1 to A7, baselines
    datasets.yaml                    dataset registry with the licence status of each source
  LICENSE
  .gitignore
```

The notebook writes its own package (`bacag/`) and tests (`bacag/tests/`) at run time, so the repository stays a single notebook plus configuration. Nothing is hidden: every module is a cell in the notebook.

## What the notebook does, in order

1. **Configuration.** Smoke mode (`BACAG_SMOKE=1`) runs a small CPU check. Full mode uses the sizes set in the config cell (defaults are printed at run time), and GPU training.
2. **Package.** Writes the modules and tests into `bacag/`.
3. **Tests.** Runs the full test suite; the notebook stops if any test fails.
4. **Data.** Downloads CC0 product photos (KoalaAI/StockImages-CC0), keeps only licence-verified records, failed decodes are logged, and generates synthetic ads with exact boxes and text labels. Overlap clearing keeps text away from the product.
5. **Splits.** Builds held-out-brand and product-disjoint splits, checks for leakage, and checks layout violations (must be zero).
6. **OCR.** Trains the text reader (CRNN with CTC) on synthetic text crops, with held-out CER and exact match.
7. **Renderer.** Joint and sequential training for three seeds, each run resumable, with LoRA checkpoints and JSON logs.
8. **Generated-ad evaluation.** Runs only when generated ads exist; failed generations stay in the denominator.
9. **Baselines.** Lists the four baselines as NOT RUN until their code is integrated.
10. **Statistics.** Paired Wilcoxon signed-rank test on seed-wise totals, with the number of pairs reported (three seeds give very low power).
11. **Figures.** Saved at 900 dpi with a fixed palette and bold outlines.
12. **Report and package.** Writes `REPORT.md` from the JSON outputs (no hard-coded numbers), a requirements file, a SHA-256 manifest, and a zip.

## Datasets

See `configs/datasets.yaml` for the licence status of every source. Summary:

- **Used:** synthetic fictional brands (generated here) and CC0 product photos (cc0-1.0 on the dataset card).
- **Excluded until licence is verified or an agreement is signed:** PKU PosterLayout (annotations need an agreement), OPA, CGL, MAdVerse, BrandDiffusion's own training sets, the Mendeley 606 ads, and any collection of commercial advertisements.
- **Not used in this repository at all:** the author's collection of brand advertisements (no licence; verbal research permission only).

Generated data (images, annotations, checkpoints) is not committed. Each run records its inputs with SHA-256 hashes.

## Running

There is one notebook and it runs at full scale. Nothing is run on a login node.

**HPC (one Slurm job, GPU):** clone the repository into a folder you own, then submit the job script in the section below. The job runs the notebook with `nbconvert` and writes everything under the work folder.

**Kaggle (GPU, Internet on):** upload `notebooks/BACAG.ipynb` and choose Run all. Outputs go to `/kaggle/working/bacag_run`. Disk use is large; the notebook keeps the LICA download to `metadata.csv` only and caps the CC0 photos at 1,000 files.

**CPU code check only:** `BACAG_SMOKE=1` skips every GPU cell. It is for checking the code, not for results.

Every number comes from a JSON file the run writes. `run_check.json` shows which stages produced output, and `cluster_claim.json` shows whether the paper-facing claim is allowed.

## Baselines and what beating them means

BrandDiffusion has no public code. We re-implement it from its paper: per-style LoRA on SDXL, saliency-based product placement, a ControlNet depth podium, SDEdit harmonisation, and luminance-based text colour. Other baselines (CreatiDesign, PosterMaker, MS-Diffusion, DSD) are compared only when their checkpoints and licences are verified.

BACAG is compared on:
- brand consistency (palette and hierarchy from the reference designs),
- product identity (DINO and CLIP similarity to the input product),
- layout accuracy (IoU and violations),
- text fidelity (OCR CER, WER, exact match),
- image quality (CLIP score and an aesthetic model, reported as support only),
- human rating (planned: a small panel with a Wilcoxon signed-rank test).

## Ablations

Defined in `configs/bacag_conditions.json`: joint versus sequential optimisation, with and without the brand encoder, with and without the layout planner, and per-loss removals (A1 to A7).

## Known limitations

- The synthetic ads are procedural: they test the pipeline, not real advertising quality.
- Text is generated by a template, so OCR results measure a controlled setting.
- Three seeds give low statistical power; more seeds are needed before any claim.
- The aesthetic model was trained on general images, not posters.
- Real-ad evaluation depends on verified public-domain or CC0 sources, which are not yet collected.

## Licence

See `LICENSE`. Third-party datasets keep their own licences (see `configs/datasets.yaml`).
