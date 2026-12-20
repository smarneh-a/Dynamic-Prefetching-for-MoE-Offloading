#!/bin/bash
# GPU job: runs OLMoE in fp32 (reference), fp16 and bf16 on the fixed prompt sets and
# writes results/precision_check_<jobid>.json plus a summary table in the .out log.
#
# Submit from the repository root, after setup_env.slurm and prepare_data.slurm:
#   mkdir -p logs results
#   sbatch scripts/precision_check.slurm

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-precision
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/precision-%j.out
#SBATCH --error=logs/precision-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh
export HF_HUB_OFFLINE=1   # weights were downloaded by prepare_data.slurm

if [ ! -f data/prompts/manifest.json ]; then
    echo "ERROR: data/prompts/manifest.json missing. Run scripts/prepare_data.slurm first." >&2
    exit 1
fi

mkdir -p results
python scripts/record_hardware.py --out "results/hardware_precision_${SLURM_JOB_ID}.json"
python scripts/precision_check.py --out "results/precision_check_${SLURM_JOB_ID}.json"
echo "precision check finished"
