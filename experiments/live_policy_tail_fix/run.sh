#!/usr/bin/env bash
# Tail-fix replay on the September 5 frozen cohorts (see README.md).
# CPU_CACHE=lmcache|none picks the tier setting; RUN_NAME names the report directory.
# Needs the pinned Qwen2.5-1.5B snapshot under $HF_HOME and a Python with Matplotlib in $PLOT_PYTHON.
# Raw output goes to node-local storage and is archived as one tarball under
# runs/live-policy/, because the home file system has a file-count quota.
set -uo pipefail
hf_home="${HF_HOME:?Set HF_HOME to the cache holding the pinned model}"
plot="${PLOT_PYTHON:?Set PLOT_PYTHON to a Python with Matplotlib}"
cpu="${CPU_CACHE:?Set CPU_CACHE to lmcache or none}"
cd "$(dirname "$0")/../.."
source environment/activate-cu129.sh  # sets its own HF_HOME; restore the caller's below
export HF_HOME="$hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
stamp=$(date +%Y%m%d-%H%M%S)
name="${RUN_NAME:?Set RUN_NAME, for example sep05_tier_on}"
report=experiments/live_policy_tail_fix/$name
[ ! -e "$report" ] || { echo "$report exists; choose another RUN_NAME"; exit 1; }
out="${OUT_DIR:-/local/slurm-job-${SLURM_JOB_ID:?Run inside a Slurm GPU job or set OUT_DIR}/tail-fix-$name-$stamp}"
archive=runs/live-policy/tail-fix-$name-$stamp
mkdir -p "$(dirname "$out")"
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
archive_raw() {
  tar -C "$(dirname "$out")" -czf "$archive-$1.tar.gz" "$(basename "$out")" "$(basename "$out").log" \
    && echo "Archived raw run to $archive-$1.tar.gz"
}
echo "RUN $name cpu=$cpu $out $(date +%T)"
python scripts/live_policy_interleaved.py --output "$out" \
  --plan runs/plans/native-lru-probe-v2.json \
  --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
  --costs experiments/recovery_cost_profile/results.json \
  --heldout-trace "$trace/2026-09-05.jsonl.zst" \
  --calibration-exclude "$trace/2026-08-30.jsonl.zst" \
  --evaluation-exclude "$trace"/2026-09-0{1,2,3,4}.jsonl.zst \
  --frozen-workload-from runs/live-policy/marginal-window256-sep05-20261210-111135-a1 \
  --policies lru statevalue statevalue_tail_fix \
  --cpu-cache "$cpu" --gpu-bytes 268435456 --policy-clock logical --arm-order counterbalanced \
  --seeds 42 43 44 > "$out.log" 2>&1 || { tail -20 "$out.log"; archive_raw failed; exit 1; }
echo "REPORT $(date +%T)"
"$plot" -m statevalue.profiling.live_interleaved --run "$out" --output "$report" \
  || { archive_raw failed; exit 1; }
archive_raw verified
echo "DONE $name $(date +%T)"
