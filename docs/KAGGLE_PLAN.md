# Kaggle GPU plan for BACAG

**Scope.** This document says which parts of the work go to Kaggle GPU sessions, and what each session needs. Everything that can run on CPU has already been done and tested in the repository (see `docs/ROADMAP_TO_PAPER.md`, Phase A).

**Check before starting.** Kaggle GPU quotas, session length, and internet access for notebooks change over time. Check the current Kaggle documentation before planning a run. The model weights (SDXL, CreatiDesign, PosterMaker, MS-Diffusion) need internet access or must be attached as Kaggle datasets, and each checkpoint's licence must be checked before use.

## Session 1: GPU smoke test (about 1 hour, small)

Ready to run: `kaggle/bacag_session1_smoke.ipynb` (built by `scripts/build_kaggle_session1.py`). It runs `scripts/sdxl_smoke.py`, which covers the identity and brand terms only. Layout and text are reported as not implemented, and the script exits non-zero until they are added and tested. The SDXL path has never run on a GPU in this repository.

Purpose: prove that the renderer objectives produce finite, non-zero gradients to the intended LoRA groups, for both joint and sequential plans.

Inputs: the 28-image pilot (or 4 to 8 images from the repository's tracked PNGs, flagged as unverified), SDXL base, the frozen product and brand encoders, the frozen OCR recogniser.

Steps:
1. Clone the repository from GitHub (`waqi786/BACAG`) into the notebook.
2. Install `requirements.txt`, pinned versions for diffusers 0.30.0 and transformers 4.44.0.
3. Run `scripts/renderer_train.py --mode joint --backend sdxl --steps 2`, then the sequential mode.
4. The run must write a log where every LoRA group changed and every term is finite. Stop if any term is NaN or a group does not change.

Output to keep: the log JSON and the GPU type and memory used. Memory notes decide the resolution and batch size for session 2.

## Session 2: Renderer training, joint and sequential (one session per condition and seed)

Conditions: BACAG-joint and BACAG-sequential, seeds 17, 42 and 2026. That is six runs.

Rules:
- The same curated training split, the same steps, the same learning rate, and the same resolution for both conditions.
- Save LoRA weights and the config every N steps, so a session timeout does not lose the run.
- Record the GPU type, run time, and peak memory for each run. Cost is a reported result.

If a session is too short, split the run and resume from the last checkpoint. Do not change the schedule between conditions to make one look better.

## Session 3: Generation and scoring

For each condition, generate outputs for the held-out test items with the same prompts, references, and seeds. Export them to the evaluation format (`scripts/evaluate_creatives.py`) and score them with the metrics in `scripts/brand_metrics.py` and `scripts/evaluate_boxes.py`.

Baselines (CreatiDesign, PosterMaker, MS-Diffusion, DSD) are run in separate sessions with their official code and checkpoints. Use identical test items, prompts, and resolution. A baseline that cannot be run reproducibly is reported as not run, not dropped silently.

## What runs on the HPC or a friend's GPU instead

Any session that exceeds Kaggle's limits can run on the cluster with `hpc/run_full_pipeline.sbatch`. That job runs as one Slurm submission, following the rules in `docs/RUN_ON_GPU.md`.

## What must NOT run on Kaggle

- Anything that uses curated data before the annotations and provenance are complete (see Phase B in the roadmap).
- Human rating collection (it needs people, not GPUs).
- Anything whose output will go into the paper without first passing the gate in `docs/ROADMAP_TO_PAPER.md`.
