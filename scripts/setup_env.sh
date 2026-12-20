#!/bin/bash
# One-time environment setup. Run on the LOGIN node (it has internet access),
# not inside a Slurm job. Compute nodes often cannot download packages.
#
# Usage, from the repository root:
#   bash scripts/setup_env.sh

set -euo pipefail

module purge
# python/3.13.0 needs libffi.so.8 (ctypes, used by torch); libffi/3.4.2 needs gcc/9.4.
module load gcc/9.4
module load libffi/3.4.2
module load python/3.13.0
module load cuda/12.6

VENV="$HOME/venvs/cosc738-offload"
if [ ! -d "$VENV" ]; then
    python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"

# Every package, including PyTorch 2.6.0 (CUDA 12.6 build), comes from the lockfile.
# Progress is shown so you can see it working.
pip install -r requirements.lock

python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
echo "setup finished: $VENV"
