#!/bin/bash
# Job C: gated prefetch (the uncertainty gate), LRU, budget 8, at the gate thresholds
# chosen from trace.slurm's predictor curve. Uses the references of a finished sweep.slurm
# job and writes into the same task folders. About 25 min per task, in parallel:
#   0 b1_interleave (16/32 slots)   1 b4_interleave (16/32 slots)   2 b8_interleave (16 slots)
#
# Submit from the repository root once trace.slurm has printed the thresholds and the
# sweep's references exist:
#   sbatch scripts/sweep_gated.slurm results/sweep_<sweep jobid> <gate80>,<gate90>
# for example: sbatch scripts/sweep_gated.slurm results/sweep_11080000 0.05,0.1
# Logs: logs/gated-<arrayjobid>_<task>.out

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-gated
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/gated-%A_%a.out
#SBATCH --error=logs/gated-%A_%a.err

set -uo pipefail

SWEEP="${1:?usage: sbatch scripts/sweep_gated.slurm results/sweep_<jobid> <gate1>,<gate2>}"
GATES="${2:?usage: sbatch scripts/sweep_gated.slurm results/sweep_<jobid> <gate1>,<gate2>}"

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh || exit 1
export HF_HUB_OFFLINE=1

case "${SLURM_ARRAY_TASK_ID}" in
    0) TASK=b1_interleave; B=1; SLOTS=16,32 ;;
    1) TASK=b4_interleave; B=4; SLOTS=16,32 ;;
    2) TASK=b8_interleave; B=8; SLOTS=16 ;;
    *) echo "unknown array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

OUT="$SWEEP/$TASK"
REF="$OUT/ref.pt"
if [ ! -f "$REF" ]; then
    echo "ERROR: $REF missing. Has sweep.slurm finished its reference for $TASK?" >&2
    exit 1
fi
W="--dtype float16 --batch-size $B --order interleave --n-prompts 8 --n-tokens 128 --out-dir $OUT"

echo; echo "=== $(date +%H:%M:%S) gated prefetch, gates $GATES, slots $SLOTS"
python scripts/run_offload.py --mode offload $W --reference "$REF" --slots "$SLOTS" --prefetch-budget 8 \
    --prefetch-min-score "$GATES"
STATUS=$?

echo; echo "=== summary"
python scripts/summarize_runs.py "$OUT" --csv "$OUT/summary.csv"
exit $STATUS
