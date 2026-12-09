# Verification record, 2026-12-08

This file records what was checked on CPU, the exact commands, and the results. It contains no experimental results. No BACAG model has been trained on GPU, and no number from this record may be used as a paper result.

## Commands and results (commit 080ca28 and later)

| Check | Command | Result |
|---|---|---|
| Unit tests | `python3 -m pytest -q tests` | 197 tests, all pass (some tests are pytest-style and are not run by unittest) |
| Notebook contract | `python3 scripts/validate_notebook.py` | 25 code cells, OK |
| Shell syntax | `bash -n hpc/*.sbatch` | OK |
| Python compile | `python3 -m compileall -q scripts bacag` | OK |
| Whitespace in last commit | `git diff --check HEAD^ HEAD` | OK |
| Inventory validation (owner-supplied set, metadata only) | `python3 scripts/validate_manifest.py manifests/brand10_inventory.jsonl` | exit 0, 0 errors, 100 warnings (rights not approved, annotations not verified) |
| Synthetic set file check | run from `bacag_workspace/data/synthetic_brands`: `validate_manifest.py manifest.jsonl --check-files` | exit 0, 0 errors, 160 rows |
| Gate, real data (default) | `preflight.py --manifest <synthetic manifest> --require-annotations` | ready false (generator labels blocked by design) |
| Gate, synthetic (pipeline test only) | same with `--allow-generator-labels` | ready true, 160 rows accepted |
| Gate, curated skeleton | `preflight.py --manifest manifests/brand10_curated_skeleton.csv --require-annotations` | ready false |

## Notes for reviewers

- The validator takes image paths relative to the current directory. Run `--check-files` from the image root, as shown above.
- The synthetic set is procedural and fictional. It tests the pipeline and the gate. It does not measure brand identity, layout quality, or user preference.
- The owner-supplied BrandDiffusion images are not in the repository. The CI audit step for them was removed with the images (commit 080ca28).

## Not verified here

- Renderer training on GPU (Kaggle or HPC), including finite gradients for each LoRA group.
- Any reported metric, baseline comparison, or Likert result.
- The R mixed-effects model (R is not installed).
- Citation details still open in `docs/CITATION_CHECK_2026-12-08.md`.

## GPU smoke test, Kaggle Tesla T4 (plumbing check only, not a result)

Commit eadacff. Script: scripts/sdxl_smoke.py. Library versions: torch 2.11.0+cu130, diffusers 0.43.0, transformers 5.27.0, peft 0.22.0. Model: stabilityai/stable-diffusion-xl-base-1.0 with madebyollin/sdxl-vae-fp16-fix. Resolution 512, LoRA rank 4, gradient checkpointing on.

| Check | Result |
|---|---|
| Implemented terms with finite, non-zero gradients on their own adapter | identity, brand, layout: all ok |
| Isolation (one adapter active per term) | each term moves only its own adapter; others no_grad |
| Layout processors installed on attn2 layers | 70 |
| Layout token position in prompt | 2 (token "product") |
| Peak GPU memory | 10.45 GB |
| Not implemented | text |
| Exit code | 1, because text is not implemented (expected) |

Notes: identity and brand targets are the same reference feature, so their losses are identical in this check. The layout gradient norm is small (0.0066 isolated) and must be watched in later runs. None of these numbers is a paper result.

## Renderer training runs, Kaggle Tesla T4 (plumbing check only, not a result)

Script: scripts/run_sdxl_renderer.py (commit a25607d). Data: 320 synthetic ads and 960 OCR crops from the Session 1 generator (seed 17). Training split only (products held out). 300 steps per stage, lr 1e-4, LoRA rank 4, 512 px. Exit code 0 for all six runs. Logged values are the mean of the last 100 steps and are training logs, not evaluation.

| Mode | Seed | Peak GPU memory (GB) | identity | brand | layout | text | total |
|---|---|---|---|---|---|---|---|
| joint | 17 | 10.68 | 0.358 | 0.361 | 0.798 | 3.981 | 5.498 |
| joint | 42 | 10.68 | 0.355 | 0.358 | 0.805 | 3.956 | 5.474 |
| joint | 2026 | 10.68 | 0.365 | 0.367 | 0.810 | 4.012 | 5.554 |
| sequential | 17 | 13.59 | 0.436 | 0.434 | 0.419 | 4.864 | 4.864 |
| sequential | 42 | 13.59 | 0.310 | 0.307 | 0.800 | 4.348 | 4.348 |
| sequential | 2026 | 13.59 | 0.353 | 0.354 | 0.413 | 4.470 | 4.470 |

Notes:
- In sequential mode, the logged `total` equals the last stage's value (text), so it is not a sum over stages.
- The OCR checkpoint (synthetic only): held-out character error rate 0.243, exact match 0.803.
- The layout term still uses only the product box. Its gradient is small; extending it to other classes is the next change.
- None of these numbers is a paper result.

## Renderer runs on CC0 product photos, Kaggle Tesla T4 (plumbing check only, not a result)

Data: 1,600 synthetic ads (100 fictional brands, 2 products each, 8 ads each, seed 17) with real CC0 product photos from KoalaAI/StockImages-CC0 (dataset card: cc0-1.0; 3,999 rows, 3,997 decoded, 2 failed and listed in failed_records.jsonl; creator not given per image). Generated with --product-dir and --clear-overlap; layout violations 0; split builder leakage errors 0. Training split: 800 samples (held-out products excluded). 300 steps per stage, lr 1e-4, rank 4, 512 px. OCR checkpoint retrained in this session (synthetic text only): held-out CER 0.240, exact match 0.825.

| Mode | Seed | Peak GPU memory (GB) | identity | brand | layout | text | total |
|---|---|---|---|---|---|---|---|
| joint | 17 | 10.68 | 0.307 | 0.322 | 0.802 | 4.006 | 5.437 |
| joint | 42 | 10.68 | 0.311 | 0.333 | 0.802 | 4.284 | 5.730 |
| joint | 2026 | 10.68 | 0.326 | 0.337 | 0.808 | 4.409 | 5.879 |
| sequential | 17 | 13.59 | 0.286 | 0.296 | 0.812 | 4.999 | 4.999 |
| sequential | 42 | 13.59 | 0.358 | 0.368 | 0.622 | 4.557 | 4.557 |
| sequential | 2026 | 13.59 | 0.364 | 0.379 | 0.409 | 5.725 | 5.725 |

Notes:
- Exit code 0 for all six runs.
- In sequential mode, the logged `total` equals the last stage's value (text), as before.
- The layout term still uses only the product box. Extending it to the other classes is still open.
- None of these numbers is a paper result. Evaluation on held-out products and brands is a separate step.
