# Shared job environment. Source it from a Slurm script after `cd "$SLURM_SUBMIT_DIR"`:
#   source scripts/env.sh
#
# HF_HOME is where model weights (about 14 GB for OLMoE) and dataset files are cached.
# The default is in your home directory. If your home quota is small, submit jobs with
# a project-directory path instead, for example:
#   HF_HOME=/path/to/project/hf_cache sbatch scripts/prepare_data.slurm
# and use the same HF_HOME for every later job.

module purge
# python/3.13.0 needs libffi.so.8 for ctypes (used by torch); compute nodes (RHEL 8)
# only have libffi.so.6, so load the cluster's libffi 3.4 module first. Lmod only
# offers libffi/3.4.2 after gcc/9.4 (the compiler python/3.13.0 was built with).
module load gcc/9.4
module load libffi/3.4.2
module load python/3.13.0
module load cuda/12.6

VENV="$HOME/venvs/cosc738-offload"
if [ ! -f "$VENV/.setup-done" ]; then
    echo "ERROR: environment not ready ($VENV/.setup-done missing)." >&2
    echo "Run 'sbatch scripts/setup_env.slurm' first and check logs/setup-<jobid>.out." >&2
    exit 1
fi
source "$VENV/bin/activate"

export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Deterministic cuBLAS (needed for run-to-run bit-identical outputs).
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

echo "venv:    $VENV"
echo "HF_HOME: $HF_HOME"
