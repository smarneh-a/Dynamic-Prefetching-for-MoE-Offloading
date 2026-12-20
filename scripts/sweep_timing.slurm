#!/bin/bash
# Job D: clean timing rerun on whole nodes (--exclusive), one configuration at a time.
# Job B's latencies were distorted because jobs on the same node (ours, and possibly other
# users') shared its PCIe and host memory bandwidth. With --exclusive no other job can run
# on the node. Cache statistics are deterministic and already final; this job is for time.
#
# One array task per batch size (interleaved order, 8 prompts x 128 tokens per domain):
#   0 b1 (~2 h)   1 b4 (~1.5 h)   2 b8 (~1.2 h)
# Each task, checking every run against job B's reference for the same workload:
#   - node state (jobs on the node, GPU use and processes, PCIe topology) and PCIe
#     bandwidth at the start; the same again at the end, to confirm nothing interfered
#   - preload baseline; LRU and LFU without prefetch at 8/16/32 slots
#   - LRU prefetch: budgets 4 and 8, budget 8 with gates 0.03 and 0.04, oracle budget 8
#     (16/32 slots; 16 only at b8)
#   - repeats of three configurations for run-to-run variance
#
# Submit from the repository root (needs results/sweep_11147322/<task>/ref.pt):
#   sbatch scripts/sweep_timing.slurm
# Results: results/timing_<arrayjobid>/<task>/ ; logs/timing-<arrayjobid>_<task>.out
# Whole nodes can take longer to get. If the tasks wait for hours, ask before switching to
# --gres=gpu:4 (all four GPUs of a node), which also keeps other GPU jobs off the node.

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-timing
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/timing-%A_%a.out
#SBATCH --error=logs/timing-%A_%a.err

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh || exit 1
export HF_HUB_OFFLINE=1

SWEEP=results/sweep_11147322
PF_SLOTS=16,32
case "${SLURM_ARRAY_TASK_ID}" in
    0) TASK=b1_interleave; B=1 ;;
    1) TASK=b4_interleave; B=4 ;;
    2) TASK=b8_interleave; B=8; PF_SLOTS=16 ;;
    *) echo "unknown array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

REF="$SWEEP/$TASK/ref.pt"
if [ ! -f "$REF" ]; then
    echo "ERROR: $REF missing (needs job B's results on the cluster)." >&2
    exit 1
fi
OUT="results/timing_${SLURM_ARRAY_JOB_ID}/${TASK}"
R="$OUT/repeat"
mkdir -p "$OUT" "$R"
BASE="--dtype float16 --batch-size $B --order interleave --n-prompts 8 --n-tokens 128 --reference $REF"
W="$BASE --out-dir $OUT"
WR="$BASE --out-dir $R"
FAILS=0
step() {
    echo; echo "=== $(date +%H:%M:%S) $*"
    "$@" || { echo "FAILED (exit $?): $*"; FAILS=$((FAILS + 1)); }
}
node_state() {  # who else is on this node, and how its GPUs are connected
    local f="$OUT/node_state_$1.txt"
    {
        echo "# $(date)  node $(hostname)"
        echo "## jobs on this node"; squeue -w "$(hostname)" -o "%.12i %.10u %.12j %.4t %.10M %b" 2>&1
        echo "## GPUs"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used,pstate --format=csv 2>&1
        echo "## GPU processes"; nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv 2>&1
        echo "## topology"; nvidia-smi topo -m 2>&1
    } > "$f"
    echo "node state ($1) -> $f"; sed -n '/## jobs/,/## GPU processes/p' "$f"
}

node_state start
step python scripts/record_hardware.py --out "$OUT/hardware.json"
step python scripts/bench_pcie.py --out "$OUT/pcie_start.json"

step python scripts/run_offload.py --mode offload $W --slots 64 --preload
step python scripts/run_offload.py --mode offload $W --slots 8,16,32 --policy lru,lfu
step python scripts/run_offload.py --mode offload $W --slots "$PF_SLOTS" --prefetch-budget 4,8
step python scripts/run_offload.py --mode offload $W --slots "$PF_SLOTS" --prefetch-budget 8 --prefetch-min-score 0.03,0.04
step python scripts/run_offload.py --mode offload $W --slots "$PF_SLOTS" --prefetch-budget 8 --prefetch-oracle

# run-to-run variance: repeat the baseline, no prefetch, and the gate at 16 slots
step python scripts/run_offload.py --mode offload $WR --slots 64 --preload
step python scripts/run_offload.py --mode offload $WR --slots 16
step python scripts/run_offload.py --mode offload $WR --slots 16 --prefetch-budget 8 --prefetch-min-score 0.04

step python scripts/bench_pcie.py --out "$OUT/pcie_end.json"
node_state end

echo; echo "=== summary"
python scripts/summarize_runs.py "$OUT" --csv "$OUT/summary.csv"
echo "failed steps: $FAILS"
[ "$FAILS" -eq 0 ]
