#!/bin/bash
# Diagnostic only: checks whether a compute node can reach the package index.
# Installs nothing. Output goes to logs/diag-<jobid>.out.
#
# Submit from the repository root:
#   mkdir -p logs
#   sbatch scripts/diagnose_network.slurm

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-diag
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/diag-%j.out
#SBATCH --error=logs/diag-%j.err

set -uo pipefail   # no -e: we want every check to run and report

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)"
echo "repo: $(pwd)"

echo "--- proxy environment ---"
env | grep -i proxy || echo "no proxy variables set"

echo "--- HTTPS check: pypi.org ---"
curl -sS -m 15 -o /dev/null -w "HTTP %{http_code}\n" https://pypi.org/simple/numpy/ \
    || echo "curl to pypi.org FAILED (exit $?)"

echo "--- HTTPS check: download.pytorch.org ---"
curl -sS -m 15 -o /dev/null -w "HTTP %{http_code}\n" https://download.pytorch.org/whl/ \
    || echo "curl to download.pytorch.org FAILED (exit $?)"

echo "--- pip dry run (resolves, installs nothing), verbose ---"
module purge
# python/3.13.0 needs libffi.so.8 (ctypes, used by torch); libffi/3.4.2 needs gcc/9.4.
module load gcc/9.4
module load libffi/3.4.2
module load python/3.13.0
module load cuda/12.6
python3 -m venv "$HOME/venvs/diag-test" 2>&1
source "$HOME/venvs/diag-test/bin/activate"
pip install -v --dry-run -r requirements.lock 2>&1 | tail -n 60
echo "pip exit status: ${PIPESTATUS[0]}"

echo "diagnostic finished"
