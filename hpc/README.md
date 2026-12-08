# BACAG HPC execution

These submission templates are intentionally generic. They request one GPU and do not assume a partition, account, queue, or a specific accelerator model. Confirm the group's allocation policy and obtain the sponsor's approval before submission. Never launch long training on a login node.

## Before submission

1. Clone the current BACAG main branch on the approved compute filesystem.
2. Create/activate a compatible Python 3.10/3.11 CUDA environment and install the pinned project requirements appropriate to the cluster.
3. Curate the dataset manifest with verifiable brand/product/source-group identities, rights status, and independently reviewed annotations.
4. Generate immutable train/validation/test/support partitions and crop-enriched reference manifests. The training script fails closed if verified product crops and scene prompts are missing.
5. Run CPU checks and one short GPU smoke test before the three-seed job.
6. Set the environment variables required by the selected script; paths must be visible from the compute node.

## Planner

Before submission, create the scheduler log directory from the repository root (`mkdir -p logs`). Export the required variables (see `run_planner_seeds.sbatch`) and submit:

```bash
sbatch hpc/run_planner_seeds.sbatch
```

The script performs a metadata/license/annotation preflight and then runs seeds 17, 42, and 2026 for both the learned permutation-invariant attention aggregator and the arithmetic-mean ablation, using identical annotation/reference manifests. This is a matched six-run planner comparison. Select checkpoints using validation only.

## Renderer

After a planner checkpoint has been selected using validation only and the renderer's single-seed smoke test has passed:

```bash
sbatch hpc/run_renderer_seeds.sbatch
```

The renderer runner keeps the training/evaluation reference manifests fixed and creates isolated seed directories. Inspect the logs and artifact manifests before launching a larger experiment.

## Safety and reproducibility

- Do not expose held-out test annotations or test support to training or model selection.
- Keep source images under their dataset terms; do not upload restricted raw images to GitHub Actions or public artifacts.
- Record commit, environment, CUDA/driver, GPU model, manifest hashes, checkpoints, seeds, failures, and timings.
- The templates request one GPU. Change resource requests only after checking local scheduler policy and the approved allocation.
- A successful scheduler job is not evidence of scientific improvement; only the frozen evaluation protocol and matched baselines establish that.
