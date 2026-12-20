#!/bin/bash
# One-time environment setup. CPU only: installs packages, uses no GPU.
# Installs in three stages; resubmitting skips stages 1-2 if already finished.
#
# Submit from the repository root:
#   mkdir -p logs
#   sbatch scripts/setup_env.slurm

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-setup
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/setup-%j.out
#SBATCH --error=logs/setup-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)"
echo "repo: $(pwd)"
echo "job:  ${SLURM_JOB_ID}"

module purge
# python/3.13.0 needs libffi.so.8 for ctypes (used by torch); compute nodes (RHEL 8)
# only have libffi.so.6, so load the cluster's libffi 3.4 module first. Lmod only
# offers libffi/3.4.2 after gcc/9.4 (the compiler python/3.13.0 was built with).
module load gcc/9.4
module load libffi/3.4.2
module load python/3.13.0

VENV="$HOME/venvs/cosc738-offload"
if [ ! -d "$VENV" ]; then
    python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"

# Use uploaded wheels with no network access if a wheels/ folder exists.
if [ -d wheels ]; then
    PIP_SOURCE=(--no-index --find-links wheels)
else
    PIP_SOURCE=()
fi

# Split requirements.lock: stage 1 = small packages (not torch, and not accelerate,
# which depends on torch and would pull in an unpinned version); stage 2 = torch alone;
# stage 3 = the whole lock, which adds the Hugging Face stack on top of the pinned torch.
grep -v '^#' requirements.lock | grep -v -E '^(torch|accelerate)==' > "$VENV/stage1.lock"
grep '^torch==' requirements.lock > "$VENV/stage2.lock"

if [ ! -f "$VENV/.stage1-done" ]; then
    echo "stage 1/3: small packages"
    pip install "${PIP_SOURCE[@]}" -r "$VENV/stage1.lock"
    touch "$VENV/.stage1-done"
else
    echo "stage 1/3: already done, skipping"
fi

if [ ! -f "$VENV/.stage2-done" ]; then
    echo "stage 2/3: PyTorch and CUDA libraries (largest download)"
    pip install "${PIP_SOURCE[@]}" -r "$VENV/stage2.lock"
    touch "$VENV/.stage2-done"
else
    echo "stage 2/3: already done, skipping"
fi

# Stage 3 always runs: pip skips packages already at the pinned version, so a
# changed requirements.lock is picked up by resubmitting this job.
echo "stage 3/3: full lock (Hugging Face stack on top of the pinned torch)"
pip install "${PIP_SOURCE[@]}" -r requirements.lock
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| transformers', transformers.__version__)"
touch "$VENV/.setup-done"

mkdir -p results
pip freeze > "results/freeze_setup_${SLURM_JOB_ID}.txt"
echo "setup finished: $VENV"
echo "package list saved: results/freeze_setup_${SLURM_JOB_ID}.txt"
