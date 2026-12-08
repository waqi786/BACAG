#!/usr/bin/env bash
#SBATCH --job-name=bacag-full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/bacag-full-%j.out

set -euo pipefail
: "${BACAG_ROOT:?Set BACAG_ROOT to the absolute path of the checked-out repository}"
: "${BACAG_VENV:?Set BACAG_VENV to the absolute path of the Python virtual environment}"

mkdir -p "$BACAG_ROOT/logs"
cd "$BACAG_ROOT"
source "$BACAG_VENV/bin/activate"
python --version
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available()); print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")'
nvidia-smi || true

set +e
python scripts/run_pipeline.py --config configs/pipeline.json
status=$?
set -e

echo "run_pipeline exit code: $status"
cat results/STATUS.md || true
exit "$status"
