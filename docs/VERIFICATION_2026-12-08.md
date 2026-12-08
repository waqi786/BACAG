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
