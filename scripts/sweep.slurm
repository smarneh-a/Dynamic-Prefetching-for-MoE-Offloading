#!/bin/bash
# Job B: the timing sweep, fp16, deterministic. One array task per workload
# (8 prompts x 128 tokens per domain):
#   0 b1_interleave   1 b1_blocked   2 b4_interleave   3 b8_interleave
# Each task runs, checking every offload run against its own resident reference:
#   - resident reference, saving the routing trace with the predictor's probabilities
#   - preload baseline: all 64 experts copied in first (no copies while timing)
#   - LRU and LFU without prefetch, 8/16/32 slots
#   - LRU prefetch, budgets 4 and 8 (16/32 slots; 16 only at b8)
#   - oracle prefetch, budget 8: the true next-layer experts (upper bound of any predictor)
# b1_blocked (the domain-shift order) runs only the reference and the no-prefetch grid.
# About 85 min for task 0, 40-60 min for the others; tasks run in parallel.
#
# Submit from the repository root:
#   mkdir -p logs results
#   sbatch scripts/sweep.slurm
# Results: results/sweep_<arrayjobid>/<task>/ ; logs/sweep-<arrayjobid>_<task>.out
# The gated-prefetch runs (sweep_gated.slurm) add to the same folders afterwards.

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --array=0-3
#SBATCH --output=logs/sweep-%A_%a.out
#SBATCH --error=logs/sweep-%A_%a.err

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh || exit 1
export HF_HUB_OFFLINE=1

if [ ! -f data/prompts/manifest.json ]; then
    echo "ERROR: data/prompts/manifest.json missing. Run scripts/prepare_data.slurm first." >&2
    exit 1
fi

PF_SLOTS=16,32
case "${SLURM_ARRAY_TASK_ID}" in
    0) TASK=b1_interleave; B=1; ORDER=interleave ;;
    1) TASK=b1_blocked;    B=1; ORDER=blocked ;;
    2) TASK=b4_interleave; B=4; ORDER=interleave ;;
    3) TASK=b8_interleave; B=8; ORDER=interleave; PF_SLOTS=16 ;;
    *) echo "unknown array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

OUT="results/sweep_${SLURM_ARRAY_JOB_ID}/${TASK}"
mkdir -p "$OUT"
REF="$OUT/ref.pt"
W="--dtype float16 --batch-size $B --order $ORDER --n-prompts 8 --n-tokens 128 --out-dir $OUT"
FAILS=0
step() {
    echo; echo "=== $(date +%H:%M:%S) $*"
    "$@" || { echo "FAILED (exit $?): $*"; FAILS=$((FAILS + 1)); }
}

step python scripts/record_hardware.py --out "$OUT/hardware.json"
step python scripts/run_offload.py --mode resident $W --save-reference "$REF" --save-trace "$OUT/trace.npz"
if [ ! -f "$REF" ]; then
    echo "ERROR: no reference ($REF); the offload runs cannot be checked. Stopping." >&2
    exit 1
fi

if [ "$TASK" != b1_blocked ]; then
    step python scripts/run_offload.py --mode offload $W --reference "$REF" --slots 64 --preload
fi
step python scripts/run_offload.py --mode offload $W --reference "$REF" --slots 8,16,32 --policy lru,lfu
if [ "$TASK" != b1_blocked ]; then
    step python scripts/run_offload.py --mode offload $W --reference "$REF" --slots "$PF_SLOTS" --prefetch-budget 4,8
    step python scripts/run_offload.py --mode offload $W --reference "$REF" --slots "$PF_SLOTS" --prefetch-budget 8 \
        --prefetch-oracle
fi

echo; echo "=== summary"
python scripts/summarize_runs.py "$OUT" --csv "$OUT/summary.csv"
echo "failed steps: $FAILS"
[ "$FAILS" -eq 0 ]
