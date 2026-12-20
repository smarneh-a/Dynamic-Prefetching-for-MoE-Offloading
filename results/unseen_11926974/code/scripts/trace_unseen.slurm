#!/bin/bash
# Job U (~45 min, 1 GPU): unseen-text control for the predictor and the gate.
#
# Our WikiText-103 prompts were very likely in OLMoE's training data (FINDINGS.md, 5 Dec).
# data/prompts/wiki2025.jsonl holds 32 x 256 tokens of English Wikipedia articles created
# after OLMoE's training data was released, formatted like WikiText-103 (built on the PC by
# scripts/prepare_wiki_unseen.py; manifest in wiki2025_manifest.json). Same domain as our
# WikiText prompts, but text the model cannot have seen. Comparing this trace with job A's
# WikiText trace (11147313) shows whether the predictor's accuracy and the gate's precision
# are inflated by training-set overlap. This is not a domain shift (that is job G task 2).
#
# Steps (batch 1, fp16, deterministic):
#  1. exactness on the new text, on the evaluation slice (first 8 prompts x 128 tokens):
#     resident reference, then the preload engine and LRU 16 slots with gated prefetch
#     (gate 0.03, budget 8), both checked step by step against it
#  2. full trace (32 x 256) with the predictor's next-layer probabilities, through the
#     preload engine, as job A and job G task 2 recorded theirs
#  3. predictor curve on that trace (CPU, seconds)
# No latency is used, so the node does not have to be exclusive.
#
# Upload first (data/ is not in git): data/prompts/wiki2025.jsonl and
# data/prompts/wiki2025_manifest.json. Submit from the repository root:
#   sbatch scripts/trace_unseen.slurm
# Results: results/unseen_<jobid>/ ; logs/unseen-<jobid>.out (ends with "failed steps: 0")
# On the PC afterwards (held-out calibration, and WikiText -> wiki2025 transfer):
#   python scripts/gate_calibration.py results/trace_11147313/trace_b1_full.npz \
#       results/unseen_<jobid>/trace_wiki2025_b1_full.npz --out results/analysis/gate_calibration_unseen.json

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-unseen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/unseen-%j.out
#SBATCH --error=logs/unseen-%j.err

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
source scripts/env.sh || exit 1
export HF_HUB_OFFLINE=1

P=data/prompts
PROMPTS="$P/wiki2025.jsonl"
# checksum of the file built on the PC on 5 Dec: the upload must arrive unchanged
EXPECTED=ebbf4fbb88011e75f5da6b578f74cd726e419ab4c4cb6095bf978d5e4d3bb1ee
if [ ! -f "$PROMPTS" ]; then
    echo "ERROR: $PROMPTS missing. Upload data/prompts/wiki2025.jsonl from the PC first." >&2
    exit 1
fi
if ! echo "$EXPECTED  $PROMPTS" | sha256sum -c --quiet; then
    echo "ERROR: $PROMPTS differs from the file built on the PC (sha256 $EXPECTED)." >&2
    exit 1
fi

OUT="results/unseen_${SLURM_JOB_ID}"
mkdir -p "$OUT/code"
# provenance: a copy of the code this job runs, with checksums
cp -p --parents src/moe_offload/*.py scripts/run_offload.py scripts/predictor_curve.py \
    scripts/trace_unseen.slurm "$OUT/code/"
(cd "$OUT/code" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
# the prompt sets are not tracked in git: keep the manifest and checksum with the results
[ -f "$P/wiki2025_manifest.json" ] && cp -p "$P/wiki2025_manifest.json" "$OUT/prompts_manifest_wiki2025.json"
sha256sum "$PROMPTS" > "$OUT/prompts_SHA256SUMS"

FAILS=0
step() {
    echo; echo "=== $(date +%H:%M:%S) $*"
    "$@" || { echo "FAILED (exit $?): $*"; FAILS=$((FAILS + 1)); }
}

step python scripts/record_hardware.py --out "$OUT/hardware.json"

# 1. exactness on the unseen text (evaluation slice)
C="$OUT/check"
W="--dtype float16 --batch-size 1 --n-prompts 8 --n-tokens 128 --order interleave --domains wiki2025 --out-dir $C"
step python scripts/run_offload.py --mode resident $W --save-reference "$C/ref.pt"
if [ -f "$C/ref.pt" ]; then
    step python scripts/run_offload.py --mode offload $W --reference "$C/ref.pt" --slots 64 --preload
    step python scripts/run_offload.py --mode offload $W --reference "$C/ref.pt" --slots 16 \
        --prefetch-budget 8 --prefetch-min-score 0.03
else
    echo "ERROR: no reference ($C/ref.pt); skipping the exactness runs." >&2
    FAILS=$((FAILS + 1))
fi

# 2. full trace with predictor probabilities (input to gate_calibration.py and the simulator)
TRACE="$OUT/trace_wiki2025_b1_full.npz"
step python scripts/run_offload.py --mode offload --dtype float16 --slots 64 --preload --batch-size 1 \
    --n-prompts 32 --n-tokens 256 --order interleave --domains wiki2025 --out-dir "$OUT/trace" \
    --save-trace "$TRACE"

# 3. predictor precision/recall per gate, per layer
step python scripts/predictor_curve.py "$TRACE" --budget 8 --out "$OUT/predictor_curve.json"

echo; echo "=== summary"
python scripts/summarize_runs.py "$C" --csv "$C/summary.csv"
echo "failed steps: $FAILS"
[ "$FAILS" -eq 0 ]
