#!/bin/bash
# CPU job: downloads the pinned OLMoE weights (about 14 GB) into HF_HOME and builds the
# fixed prompt sets in data/prompts/. Needs internet; uses no GPU.
#
# Submit from the repository root, after setup_env.slurm has finished:
#   mkdir -p logs
#   sbatch scripts/prepare_data.slurm

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-data
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/data-%j.out
#SBATCH --error=logs/data-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}"
source scripts/env.sh

mkdir -p "$HF_HOME"
echo "--- free space where the model will be stored ---"
df -h "$HF_HOME"
quota -s 2>/dev/null || true

python scripts/prepare_data.py --out data/prompts --n 32 --length 256

echo "--- model cache size ---"
du -sh "$HF_HOME"
echo "data preparation finished"
