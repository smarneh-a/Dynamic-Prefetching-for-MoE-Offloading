#!/bin/bash
# Job G (7 Dec): when should prefetch abstain? The brief's central test, completed:
# the transfer-budgeted uncertainty gate against always prefetching under competing PCIe
# traffic (steady and bursty) and under a strong domain shift, with the cache budget and
# the demand-aware transfer budget as ablations. Hypotheses H1-H5 in REVIEW.md, section 3.
# Code v5 (git log: "v5: cache budget ..." and "Max gate option ..."); every result JSON
# records the code hashes, and each piece archives its code in <piece>/code/.
#
# Each piece runs its levels one after another on the same whole node (2 GPUs), so every
# comparison is within one node. 16 slots, LRU, 8 prompts x 128 tokens per domain; every
# run checked step by step against the resident reference (router never touched).
#
# Array tasks, most important first:
#   0  b1   none + neighbor   8 configs                       (~1.7 h)
#   1  b4   none + neighbor   8 configs                       (~1.4 h)
#   2  b1   code shift: code trace (32 x 256), WikiText/code reference, none + neighbor,
#           5 configs (needs data/prompts/code.jsonl from prepare_code.slurm)   (~1.6 h)
#   3  b1   bursty neighbor traffic (20 s on / 20 s off), 8 configs           (~0.9 h)
#   4  b4   none + same       8 configs                       (~1.4 h)
#   5  b1   none + same       8 configs                       (~1.7 h)
#   6  b8   none + neighbor   5 configs                       (~1.0 h)
# Traffic: "neighbor" = scripts/pcie_load.py copying nonstop to the allocated GPU nearest
# ours; "same" = the same load on our own GPU; "burst" = the neighbor load switched on and
# off every 20 s, switch times (epoch s) in <level>/phases.log, to be matched with the
# t_wall column of the per-step CSVs.
#
# Configurations ("gate" = threshold 0.03 on the highest per-token score, --gate-max 1,
# identical to job E's gate 0.03 at batch 1):
#   8 configs: no prefetch | always top-8 | gate | gate + cache budget | gate + transfer
#              budget | gate + transfer budget + cache budget | gate + demand-aware budget |
#              gate + demand-aware budget + cache budget (the full policy)
#   5 configs: no prefetch | always | gate | gate + demand-aware budget |
#              gate + demand-aware budget + cache budget
# All runs time every copy (--track-link).
#
# Submit from the repository root (needs results/sweep_11147322/<task>/ref.pt on the
# cluster, and for task 2 data/prompts/code.jsonl):
#   sbatch scripts/prepare_code.slurm                       # note its job id, P
#   sbatch --array=0,1,3-6 scripts/abstention.slurm         # note its array job id, G
#   sbatch --array=2 --dependency=afterok:P scripts/abstention.slurm
# (Task 2 then gets its own array job id.) Results: results/abstention_<arrayjobid>/<piece>/
# Logs: logs/abstention-<arrayjobid>_<task>.out

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-abstain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:45:00
#SBATCH --array=0-6
#SBATCH --output=logs/abstention-%A_%a.out
#SBATCH --error=logs/abstention-%A_%a.err

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh || exit 1
export HF_HUB_OFFLINE=1

SWEEP=results/sweep_11147322
SET=full8
DOMAIN_ARGS=""
case "${SLURM_ARRAY_TASK_ID}" in
    0) PIECE=b1_neighbor;   TASK=b1_interleave; B=1; LEVELS="none neighbor" ;;
    1) PIECE=b4_neighbor;   TASK=b4_interleave; B=4; LEVELS="none neighbor" ;;
    2) PIECE=b1_code_shift; TASK="";            B=1; LEVELS="none neighbor"; SET=small5
       DOMAIN_ARGS="--domains wikitext,code" ;;
    3) PIECE=b1_burst;      TASK=b1_interleave; B=1; LEVELS="burst" ;;
    4) PIECE=b4_same;       TASK=b4_interleave; B=4; LEVELS="none same" ;;
    5) PIECE=b1_same;       TASK=b1_interleave; B=1; LEVELS="none same" ;;
    6) PIECE=b8_neighbor;   TASK=b8_interleave; B=8; LEVELS="none neighbor"; SET=small5 ;;
    *) echo "unknown array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac
OUT="results/abstention_${SLURM_ARRAY_JOB_ID}/${PIECE}"
mkdir -p "$OUT/code"
# provenance: a copy of the code this job runs, with checksums
cp -p --parents src/moe_offload/*.py scripts/run_offload.py scripts/pcie_load.py scripts/nearest_gpu.py \
    scripts/bench_pcie.py scripts/abstention.slurm "$OUT/code/"
(cd "$OUT/code" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)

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
start_load() {  # $1 = log file, then pcie_load.py arguments; returns once the load is copying
    local log="$1"; shift
    python scripts/pcie_load.py --seconds 20000 "$@" > "$log" 2>&1 &
    LOAD_PID=$!
    for _ in $(seq 180); do
        grep -q "^ready" "$log" 2>/dev/null && { echo "load running (pid $LOAD_PID): $*"; return 0; }
        kill -0 "$LOAD_PID" 2>/dev/null || break
        sleep 1
    done
    echo "ERROR: traffic load did not start; see $log" >&2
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

# --- reference (and, for the shift piece, the code trace) ---
if [ -n "$TASK" ]; then
    REF="$SWEEP/$TASK/ref.pt"
    if [ ! -f "$REF" ]; then
        echo "ERROR: $REF missing (needs job B's results on the cluster)." >&2
        exit 1
    fi
else
    if [ ! -f data/prompts/code.jsonl ]; then
        echo "ERROR: data/prompts/code.jsonl missing. Run scripts/prepare_code.slurm first." >&2
        exit 1
    fi
    # the prompt sets are not tracked in git: keep their manifest and checksums with the results
    cp -p data/prompts/manifest.json "$OUT/prompts_manifest.json"
    sha256sum data/prompts/wikitext.jsonl data/prompts/fineweb.jsonl data/prompts/code.jsonl > "$OUT/prompts_SHA256SUMS"
    # routing trace with predictor probabilities on the whole code set, through the preload
    # engine (bit-identical to the resident model): input to the offline simulator and to
    # the gate-calibration analysis on code
    step python scripts/run_offload.py --mode offload --slots 64 --preload --batch-size 1 --n-prompts 32 \
        --n-tokens 256 --order interleave --domains code --out-dir "$OUT/trace_code" \
        --save-trace "$OUT/trace_code_b1_full.npz"
    # resident reference of the WikiText/code stream, with its trace (simulator validation)
    step python scripts/run_offload.py --mode resident --batch-size $B --n-prompts 8 --n-tokens 128 \
        --order interleave $DOMAIN_ARGS --out-dir "$OUT/reference" --save-reference "$OUT/ref.pt" \
        --save-trace "$OUT/trace.npz"
    REF="$OUT/ref.pt"
    if [ ! -f "$REF" ]; then
        echo "ERROR: the reference run failed; no offload runs." >&2
        exit 1
    fi
fi

BASE="--dtype float16 --batch-size $B --order interleave --n-prompts 8 --n-tokens 128 $DOMAIN_ARGS --reference $REF --track-link"
GATE="--prefetch-budget 8 --prefetch-min-score 0.03 --gate-max 1"
run_set() {  # $1 = output folder
    local D="$1"
    step python scripts/run_offload.py --mode offload $BASE --out-dir "$D" --slots 16 --prefetch-budget 0,8 \
        --prefetch-min-score 0
    if [ "$SET" = full8 ]; then
        step python scripts/run_offload.py --mode offload $BASE --out-dir "$D" --slots 16 $GATE \
            --transfer-fraction 0,1 --transfer-demand 0,1 --cache-guard 0,1
    else
        step python scripts/run_offload.py --mode offload $BASE --out-dir "$D" --slots 16 $GATE
        step python scripts/run_offload.py --mode offload $BASE --out-dir "$D" --slots 16 $GATE \
            --transfer-fraction 1 --transfer-demand 1 --cache-guard 0,1
    fi
}

NEAR=1
case " $LEVELS " in
    *" neighbor "*|*" burst "*)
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
        neighbor) start_load "$D/load.log" --device "$NEAR" --duty 1.0 || { FAILS=$((FAILS + 1)); continue; } ;;
        same)     start_load "$D/load.log" --device 0 --duty 1.0 || { FAILS=$((FAILS + 1)); continue; } ;;
        burst)    start_load "$D/load.log" --device "$NEAR" --on-s 20 --off-s 20 --phase-log "$D/phases.log" \
                      || { FAILS=$((FAILS + 1)); continue; } ;;
    esac
    node_state "$LEVEL"
    step python scripts/bench_pcie.py --out "$D/pcie.json"
    run_set "$D"
    stop_load
done

node_state end
echo; echo "=== summary"
for LEVEL in $LEVELS; do
    echo "--- $LEVEL"; python scripts/summarize_runs.py "$OUT/$LEVEL" --csv "$OUT/$LEVEL/summary.csv"
done
echo "failed steps: $FAILS"
[ "$FAILS" -eq 0 ]
