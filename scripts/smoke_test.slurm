#!/bin/bash
# Phase 0 smoke test: confirms the environment, GPU visibility, and hardware record.
#
# Installs nothing: run scripts/setup_env.slurm (CPU) first.
#
# Submit from the repository root:
#   mkdir -p logs results
#   sbatch scripts/smoke_test.slurm

#SBATCH --job-name=cosc738-smoke
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/smoke-%j.out
#SBATCH --error=logs/smoke-%j.err

set -euo pipefail

# Run from the directory the job was submitted from (the repository root).
cd "${SLURM_SUBMIT_DIR}"

echo "node: $(hostname)"
echo "repo: $(pwd)"
echo "job:  ${SLURM_JOB_ID}"

source scripts/env.sh   # stops with a clear message if setup has not finished
echo "python: $(which python)"

# Save the exact package versions this environment resolved, including the
# CUDA libraries PyTorch pulls in. Copy this file into requirements.lock.
mkdir -p results
pip freeze > "results/freeze_${SLURM_JOB_ID}.txt"
echo "freeze saved: results/freeze_${SLURM_JOB_ID}.txt"

echo "--- GPU visibility ---"
nvidia-smi

echo "--- unit tests (CPU) ---"
PYTHONPATH=src python -m pytest -q

echo "--- hardware record (GPU) ---"
python scripts/record_hardware.py --out "results/hardware_smoke_${SLURM_JOB_ID}.json"
cat "results/hardware_smoke_${SLURM_JOB_ID}.json"

echo "--- CUDA check ---"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible'; print('CUDA OK:', torch.cuda.get_device_name(0), 'torch', torch.__version__)"

echo "smoke test passed"
