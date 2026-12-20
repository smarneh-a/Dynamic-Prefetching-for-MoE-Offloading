#!/bin/bash
# Job E, smaller pieces: the same experiment as contention.slurm (same code, same five
# configurations, same traffic levels), split so that each piece fits any GPU node.
# contention.slurm asks for 4 GPUs on a whole node, which only gpu-11-[1-3] have; this asks
# for 2 GPUs on a whole node (all six gpu-partition nodes qualify) and runs about 1 h.
#
# Each piece runs the no-traffic level first and then one traffic level on the same node,
# so every traffic result has its own baseline; the repeated no-traffic runs on different
# nodes also show how much nodes differ.
#
# Array tasks (8 prompts x 128 tokens per domain, 16 slots, LRU), most important first:
#   0  b1 interleaved   none + same       (~1 h)
#   1  b4 interleaved   none + same       (~1 h)
#   2  b1 blocked       none              (~30 min; the domain-shift order)
#   3  b1 interleaved   none + neighbor   (~1 h)
#   4  b4 interleaved   none + neighbor   (~1 h)
# Traffic levels: none; "neighbor" = scripts/pcie_load.py copying nonstop to the other
# allocated GPU that shares the most PCIe path with ours; "same" = the same load on our own GPU.
# Configurations at each level:
#   no prefetch | always prefetch (top-8) | static gate 0.03 | transfer budget only |
#   transfer-budgeted gate (gate 0.03 + transfer budget, fraction 1.0)
# All runs time every copy (--track-link), so each reports the bandwidth it really got.
#
# Submit from the repository root (needs results/sweep_11147322/<task>/ref.pt):
#   sbatch scripts/contention_split.slurm              # all five pieces
#   sbatch --array=0-2 scripts/contention_split.slurm  # only some of them
# Results: results/contention_split_<arrayjobid>/<piece>/<level>/ ;
#          logs/contention-split-<arrayjobid>_<task>.out

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-contention-split
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/contention-split-%A_%a.out
#SBATCH --error=logs/contention-split-%A_%a.err

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh || exit 1
export HF_HUB_OFFLINE=1

SWEEP=results/sweep_11147322
case "${SLURM_ARRAY_TASK_ID}" in
    0) PIECE=b1_same;     TASK=b1_interleave; B=1; ORDER=interleave; LEVELS="none same" ;;
    1) PIECE=b4_same;     TASK=b4_interleave; B=4; ORDER=interleave; LEVELS="none same" ;;
    2) PIECE=b1_blocked;  TASK=b1_blocked;    B=1; ORDER=blocked;    LEVELS="none" ;;
    3) PIECE=b1_neighbor; TASK=b1_interleave; B=1; ORDER=interleave; LEVELS="none neighbor" ;;
    4) PIECE=b4_neighbor; TASK=b4_interleave; B=4; ORDER=interleave; LEVELS="none neighbor" ;;
    *) echo "unknown array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac
REF="$SWEEP/$TASK/ref.pt"
if [ ! -f "$REF" ]; then
    echo "ERROR: $REF missing (needs job B's results on the cluster)." >&2
    exit 1
fi
OUT="results/contention_split_${SLURM_ARRAY_JOB_ID}/${PIECE}"
mkdir -p "$OUT/code"
# provenance: a copy of the code this job runs, with checksums (each result JSON also
# records the hashes under env.code)
cp -p --parents src/moe_offload/*.py scripts/run_offload.py scripts/pcie_load.py scripts/nearest_gpu.py \
    scripts/bench_pcie.py scripts/contention_split.slurm "$OUT/code/"
(cd "$OUT/code" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
BASE="--dtype float16 --batch-size $B --order $ORDER --n-prompts 8 --n-tokens 128 --reference $REF --track-link"
GRID="--slots 16 --prefetch-budget 0,8 --prefetch-min-score 0,0.03 --transfer-fraction 0,1"
FAILS=0
LOAD_PID=""
step() {
    echo; echo "=== $(date +%H:%M:%S) $*"
    "$@" || { echo "FAILED (exit $?): $*"; FAILS=$((FAILS + 1)); }
}
node_state() {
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
start_load() {  # $1 = visible GPU index, $2 = log file; returns once the load is copying
    python scripts/pcie_load.py --device "$1" --duty 1.0 --seconds 20000 > "$2" 2>&1 &
    LOAD_PID=$!
    for _ in $(seq 180); do
        grep -q "^ready" "$2" 2>/dev/null && { echo "load running on visible GPU $1 (pid $LOAD_PID)"; return 0; }
        kill -0 "$LOAD_PID" 2>/dev/null || break
        sleep 1
    done
    echo "ERROR: traffic load did not start; see $2" >&2
    return 1
}
stop_load() {
    if [ -n "$LOAD_PID" ]; then
        kill "$LOAD_PID" 2>/dev/null; wait "$LOAD_PID" 2>/dev/null; LOAD_PID=""
    fi
}
trap stop_load EXIT

node_state start
step python scripts/record_hardware.py --out "$OUT/hardware.json"
NEAR=1
case " $LEVELS " in
    *" neighbor "*)
        # with 2 GPUs allocated, visible 1 is the only other one unless Slurm hands us the
        # whole node; if the topology cannot be read, fall back to visible 1
        NEAR=$(python scripts/nearest_gpu.py --explain 2>"$OUT/nearest_gpu.txt") \
            || { NEAR=1; echo "nearest_gpu.py failed; using visible 1" >> "$OUT/nearest_gpu.txt"; }
        echo "our GPU: visible 0; neighbor for the load: visible $NEAR ($(tr '\n' ' ' < "$OUT/nearest_gpu.txt"))" ;;
esac

for LEVEL in $LEVELS; do
    D="$OUT/$LEVEL"
    mkdir -p "$D"
    case "$LEVEL" in
        none)     ;;
        neighbor) start_load "$NEAR" "$D/load.log" || { FAILS=$((FAILS + 1)); continue; } ;;
        same)     start_load 0 "$D/load.log" || { FAILS=$((FAILS + 1)); continue; } ;;
    esac
    node_state "$LEVEL"
    step python scripts/bench_pcie.py --out "$D/pcie.json"
    step python scripts/run_offload.py --mode offload $BASE --out-dir "$D" $GRID
    stop_load
done

node_state end
echo; echo "=== summary"
for LEVEL in $LEVELS; do
    echo "--- $LEVEL"; python scripts/summarize_runs.py "$OUT/$LEVEL" --csv "$OUT/$LEVEL/summary.csv"
done
echo "failed steps: $FAILS"
[ "$FAILS" -eq 0 ]
