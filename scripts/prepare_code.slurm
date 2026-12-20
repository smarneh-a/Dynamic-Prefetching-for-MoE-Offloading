#!/bin/bash
# CPU job (~5 min): builds the code prompt set for job G's domain-shift task:
# data/prompts/code.jsonl, 32 Python files x 256 tokens from codeparrot-clean-valid at a
# pinned commit. Leaves wikitext.jsonl and fineweb.jsonl untouched (only the manifest
# gains a "code" entry; a copy of the old manifest is kept). Needs internet; no GPU.
#
# Submit from the repository root before job G task 2:
#   sbatch scripts/prepare_code.slurm
# Check: logs/data-code-<jobid>.out ends with "code prompts ready".

#SBATCH --account=teach0030
#SBATCH --job-name=cosc738-code
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/data-code-%j.out
#SBATCH --error=logs/data-code-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}"
source scripts/env.sh

P=data/prompts
if [ ! -f "$P/manifest.json" ]; then
    echo "ERROR: $P/manifest.json missing: this job adds to the existing prompt sets." >&2
    exit 1
fi
cp -p "$P/manifest.json" "$P/manifest.before_code_${SLURM_JOB_ID}.json"
sha256sum "$P/wikitext.jsonl" "$P/fineweb.jsonl" > "$P/sha256_before_code.txt"

python scripts/prepare_data.py --out "$P" --n 32 --length 256 --domains code

# the existing prompt sets must be byte-identical afterwards
sha256sum -c "$P/sha256_before_code.txt"
sha256sum "$P/code.jsonl"
python - <<'EOF'
import json
m = json.load(open("data/prompts/manifest.json"))
c = m["domains"]["code"]
print("code set:", c["dataset"], c["dataset_revision"][:12], len(c["sources"]), "files,",
      len({s["repo_name"] for s in c["sources"]}), "repositories")
EOF
echo "code prompts ready"
