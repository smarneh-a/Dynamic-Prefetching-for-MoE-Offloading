#!/bin/bash
# Job A (about 80 min). Run it next to sweep.slurm; they do not depend on each other.
#  1. Routing trace with the predictor's next-layer probabilities on the full prompt set
#     (32 prompts x 256 tokens per domain, batch 1), recorded through the preload engine
#     (bit-identical to the resident model and about 2x faster). Input to the offline
#     cache simulator.
#  2. Predictor precision/recall per gate threshold from that trace, with the thresholds
#     for sweep_gated.slurm (printed at the end of the log).
#  3. Deterministic-off check: is the V100 still bit-identical with
#     torch.use_deterministic_algorithms off? (Side result; the sweep keeps it on.)
#
# Submit from the repository root:
#   mkdir -p logs results
#   sbatch scripts/trace.slurm
# Results: results/trace_<jobid>/ and logs/trace-<jobid>.out

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-trace
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/trace-%j.out
#SBATCH --error=logs/trace-%j.err

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh || exit 1
export HF_HUB_OFFLINE=1

if [ ! -f data/prompts/manifest.json ]; then
    echo "ERROR: data/prompts/manifest.json missing. Run scripts/prepare_data.slurm first." >&2
    exit 1
fi

OUT="results/trace_${SLURM_JOB_ID}"
mkdir -p "$OUT"
FAILS=0
step() {
    echo; echo "=== $(date +%H:%M:%S) $*"
    "$@" || { echo "FAILED (exit $?): $*"; FAILS=$((FAILS + 1)); }
}

step python scripts/record_hardware.py --out "$OUT/hardware.json"
step python -m pytest -q tests

# 1. full-prompt trace (batch 1)
TRACE="$OUT/trace_b1_full.npz"
step python scripts/run_offload.py --mode offload --slots 64 --preload --batch-size 1 \
    --n-prompts 32 --n-tokens 256 --order interleave --out-dir "$OUT/full" --save-trace "$TRACE"

# 2. predictor curve and gate thresholds
step python scripts/predictor_curve.py "$TRACE" --budget 8 --out "$OUT/predictor_curve.json"

# 3. deterministic-off check (batch 1, the sweep's workload)
D="$OUT/detcheck"
W="--batch-size 1 --n-prompts 8 --n-tokens 128 --order interleave --out-dir $D"
step python scripts/run_offload.py --mode resident $W --save-reference "$D/ref.pt"
step python scripts/run_offload.py --mode resident $W --no-deterministic --reference "$D/ref.pt"
step python scripts/run_offload.py --mode offload $W --no-deterministic --reference "$D/ref.pt" \
    --slots 16 --prefetch-budget 0,8

echo; echo "=== summary"
python scripts/summarize_runs.py "$OUT" --csv "$OUT/summary.csv"
echo "failed steps: $FAILS"
echo "next: sbatch scripts/sweep_gated.slurm results/sweep_<sweep jobid> <gate80>,<gate90>  (gates printed above)"
[ "$FAILS" -eq 0 ]
