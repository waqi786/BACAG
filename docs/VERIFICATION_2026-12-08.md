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
