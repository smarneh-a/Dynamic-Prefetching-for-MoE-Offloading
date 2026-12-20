#!/bin/bash
# GPU job: profiles fp16 decode steps of the resident model and the offload engine to find
# where the ~130 ms per-step floor seen in the check job comes from. About 15-25 minutes.
#
# Submit from the repository root:
#   mkdir -p logs results
#   sbatch scripts/profile.slurm
# Results: results/profile_<jobid>/ (profile.json, ops_*.txt tables, trace_*.json for
# https://ui.perfetto.dev) and the summary in logs/profile-<jobid>.out.

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-profile
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/profile-%j.out
#SBATCH --error=logs/profile-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh
export HF_HUB_OFFLINE=1

if [ ! -f data/prompts/manifest.json ]; then
    echo "ERROR: data/prompts/manifest.json missing. Run scripts/prepare_data.slurm first." >&2
    exit 1
fi

python scripts/profile_step.py --out-dir "results/profile_${SLURM_JOB_ID}"
echo "profiling finished"
