#!/usr/bin/env bash
#SBATCH --job-name=bacag-planner
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/bacag-planner-%j.out

set -euo pipefail
: "${BACAG_ROOT:?Set BACAG_ROOT to the checked-out repository path}"
: "${BACAG_VENV:?Set BACAG_VENV to the Python virtual environment}"
: "${BACAG_CURATED_MANIFEST:?Set curated CSV manifest path}"
: "${BACAG_IMAGE_ROOT:?Set image root}"
: "${BACAG_TRAIN_ANNOTATIONS:?Set independently verified train annotations}"
: "${BACAG_VAL_ANNOTATIONS:?Set independently verified validation annotations}"
: "${BACAG_TRAIN_TRIPLETS:?Set crop-enriched train reference manifest}"
: "${BACAG_VAL_TRIPLETS:?Set crop-enriched validation reference manifest}"
: "${BACAG_DATASET_AUDIT:?Set dataset audit JSON path}"
: "${BACAG_OUTPUT:?Set experiment output directory}"

mkdir -p "$BACAG_ROOT/logs" "$BACAG_OUTPUT"
cd "$BACAG_ROOT"
source "$BACAG_VENV/bin/activate"
python --version
python -c 'import torch; print("torch",torch.__version__); print("cuda",torch.cuda.is_available()); print("gpu",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")'
nvidia-smi
python scripts/preflight.py --manifest "$BACAG_CURATED_MANIFEST" --image-root "$BACAG_IMAGE_ROOT" --require-annotations
for aggregation in attention mean; do
  python scripts/run_planner_seeds.py \
    --train-annotations "$BACAG_TRAIN_ANNOTATIONS" \
    --val-annotations "$BACAG_VAL_ANNOTATIONS" \
    --train-triplets "$BACAG_TRAIN_TRIPLETS" \
    --val-triplets "$BACAG_VAL_TRIPLETS" \
    --image-root "$BACAG_IMAGE_ROOT" \
    --dataset-audit "$BACAG_DATASET_AUDIT" \
    --brand-aggregation "$aggregation" \
    --output "$BACAG_OUTPUT/$aggregation" --seeds 17 42 2026 --epochs 30 --batch-size 8 --lr 0.0002
done
