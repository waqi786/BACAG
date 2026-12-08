#!/usr/bin/env bash
#SBATCH --job-name=bacag-renderer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/bacag-renderer-%j.out

set -euo pipefail
: "${BACAG_ROOT:?Set BACAG_ROOT to the checked-out repository path}"
: "${BACAG_VENV:?Set BACAG_VENV to the Python virtual environment}"
: "${BACAG_NOTEBOOK:?Set notebook path}"
: "${BACAG_TRAIN_TRIPLETS:?Set crop-enriched train reference manifest}"
: "${BACAG_EVAL_TRIPLETS:?Set isolated validation reference manifest}"
: "${BACAG_PLANNER_CHECKPOINT:?Set selected planner checkpoint from validation only}"
: "${BACAG_OUTPUT:?Set renderer experiment output directory}"

mkdir -p "$BACAG_ROOT/logs" "$BACAG_OUTPUT"
cd "$BACAG_ROOT"
source "$BACAG_VENV/bin/activate"
python --version
python -c 'import torch; print("torch",torch.__version__); print("cuda",torch.cuda.is_available()); print("gpu",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")'
nvidia-smi
python scripts/run_renderer_seeds.py \
  --notebook "$BACAG_NOTEBOOK" \
  --triplets "$BACAG_TRAIN_TRIPLETS" \
  --eval-triplets "$BACAG_EVAL_TRIPLETS" \
  --planner-checkpoint "$BACAG_PLANNER_CHECKPOINT" \
  --output "$BACAG_OUTPUT" --seeds 17 42 2026 --timeout -1
