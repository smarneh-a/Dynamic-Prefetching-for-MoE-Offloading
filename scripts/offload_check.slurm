#!/bin/bash
# GPU job: first real run of the offload engine. Checks that it is bit-identical to the
# resident model on the V100 (fp16 and fp32), measures PCIe bandwidth and copy/compute
# overlap, and gives first timings for the sweep plan. Small workload: 4 prompts per domain,
# 64 decode steps each. A failing step is reported and the job moves on to the next.
#
# Submit from the repository root, after prepare_data.slurm has finished:
#   mkdir -p logs results
#   sbatch scripts/offload_check.slurm
# Results: results/check_<jobid>/ (one .csv and .json per run) and the table at the end of
# logs/check-<jobid>.out.

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --output=logs/check-%j.out
#SBATCH --error=logs/check-%j.err

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh || exit 1
export HF_HUB_OFFLINE=1   # weights were downloaded by prepare_data.slurm

if [ ! -f data/prompts/manifest.json ]; then
    echo "ERROR: data/prompts/manifest.json missing. Run scripts/prepare_data.slurm first." >&2
    exit 1
fi

OUT="results/check_${SLURM_JOB_ID}"
mkdir -p "$OUT"
FAILS=0
step() {
    echo; echo "=== $(date +%H:%M:%S) $*"
    "$@" || { echo "FAILED (exit $?): $*"; FAILS=$((FAILS + 1)); }
}
W="--n-prompts 4 --n-tokens 64 --out-dir $OUT"

step python scripts/record_hardware.py --out "$OUT/hardware.json"
step python scripts/bench_pcie.py --out "$OUT/pcie.json"
step python -m pytest -q tests

for DT in float16 float32; do
    REF="$OUT/ref_${DT}_b1.pt"
    step python scripts/run_offload.py --mode resident --dtype $DT --batch-size 1 $W --save-reference "$REF"
    # repeat of the resident run, checked against the first: is the GPU run deterministic?
    step python scripts/run_offload.py --mode resident --dtype $DT --batch-size 1 $W --reference "$REF" \
        --out-dir "$OUT/repeat"
    if [ "$DT" = float16 ]; then GRID="--slots 8,16,32,64 --policy lru,lfu --prefetch-budget 0,8"
    else GRID="--slots 8,64 --policy lru --prefetch-budget 0,8"; fi
    step python scripts/run_offload.py --mode offload --dtype $DT --batch-size 1 $W --reference "$REF" $GRID
done

# batch of 4 (fp16 only): more distinct experts per step
REF="$OUT/ref_float16_b4.pt"
step python scripts/run_offload.py --mode resident --dtype float16 --batch-size 4 $W --save-reference "$REF"
step python scripts/run_offload.py --mode offload --dtype float16 --batch-size 4 $W --reference "$REF" \
    --slots 16,64 --policy lru --prefetch-budget 0,8

echo; echo "=== summary"
python scripts/summarize_runs.py "$OUT" --csv "$OUT/summary.csv"
echo "failed steps: $FAILS"
[ "$FAILS" -eq 0 ]
