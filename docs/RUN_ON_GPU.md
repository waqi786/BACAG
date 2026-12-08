# Running the BACAG pipeline on a GPU machine

This guide is for the person who runs the experiments. Run everything from the repository root.

## What you need

- One NVIDIA GPU with at least 24 GB memory (SDXL with ControlNet and LoRA training).
- Python 3.10 or 3.11, and a CUDA build of PyTorch.
- The curated dataset files described below. They are not in this repository.

## Setup (once)

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
```

The unit tests must pass before you start. They run on CPU.

## Inputs you must provide

1. `bacag_workspace/data/curated_manifest.csv` with the columns
   `image_path, brand_id, product_id, split_group, source_dataset, license_status, annotation_status`.
   Brand and product IDs must come from a human-checked source. Do not infer them from folder names.
2. `bacag_workspace/data/raw/`, the image folder that `image_path` refers to.
3. `bacag_workspace/data/annotations/semantic_annotations.jsonl`, one JSON object per image,
   following `schemas/semantic_annotations.schema.json`. Only `adjudicated` or
   `double_annotator_agreement` regions are used for training.

If these files are missing, the pipeline stops at the data gate and writes the reason to `results/STATUS.md`.

## Run on HPC (one Slurm job)

```bash
cd /absolute/path/to/BACAG
BACAG_ROOT=/absolute/path/to/BACAG BACAG_VENV=/absolute/path/to/venv sbatch hpc/run_full_pipeline.sbatch
```

The job requests one GPU and never runs on a login node. The pipeline detects the GPU itself. The job's log shows the GPU name and the final `results/STATUS.md`.

## Run on a single machine

```bash
python scripts/run_pipeline.py
```

The runner executes these stages in order:

| Stage | What it does |
|---|---|
| data_gate | Runs `scripts/preflight.py` (licence, IDs, split leakage, annotation status) |
| annotation_validation | Validates the annotation JSONL |
| splits | Product-disjoint seen-brand split (and unseen-brand split if configured) |
| triplets | 3-shot brand reference sets and product crops for train, validation and test |
| planner_inputs | Per-split annotation files |
| planner_train_attention, planner_train_mean | Planner training for seeds 17, 42, 2026 |
| planner_eval_attention, planner_eval_mean | Validation predictions and class-wise box metrics |
| renderer | Renderer training through the notebook. Runs only when a CUDA GPU is detected; otherwise it is blocked and recorded |
| report | Tables, figures and `results/RESULTS.md` |

A run that is interrupted can be restarted with the same command. Stages whose inputs have not changed are skipped.
Use `--force` to rerun everything.

Exit code 0 means every stage passed. Exit code 2 means at least one stage is blocked or failed.
Read `results/STATUS.md` for the reason.

## Outputs

- `results/STATUS.md` and `results/STATUS.json`: status of every stage.
- `results/planner/<method>/metrics_seed_<seed>.json`: validation metrics per seed.
- `results/planner/<method>/predictions_seed_<seed>.jsonl`: raw predictions, so every number can be recomputed.
- `results/RESULTS.md` and `results/tables_and_figures/`: tables (CSV) and figures (900 dpi JPEG).
- `results/stage_state/`: per-stage fingerprints and timings.

## Known gaps (read before you claim results)

- The renderer stage trains and runs inside the notebook. It does not yet export generated images to the
  prediction format used by `scripts/evaluate_creatives.py`, so the generation metrics (OCR, brand and product
  retrieval, paired comparisons across conditions) are not produced by the pipeline yet. The renderer stage
  reports this as blocked on purpose.
- External baselines (PosterMaker, MS-Diffusion, IP-Adapter, EasyRef) are not wired in. Run them only with
  official code, weights and licences, on the same query set.
- Human preference evaluation is not automated. Use `docs/METRICS_EVALUATION_STANDARD.md`.
- A pipeline that finishes is not evidence of improvement. Claims need the predeclared protocol in
  `docs/EXPERIMENT_PROTOCOL.md` and the metric rules in `docs/METRICS_EVALUATION_STANDARD.md`.
