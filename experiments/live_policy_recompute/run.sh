#!/usr/bin/env bash
# Recompute-fallback replication of the September 5 oracle comparison (see README.md).
# Needs: the pinned Qwen2.5-1.5B snapshot under $HF_HOME and a Python with Matplotlib in $PLOT_PYTHON.
# Raw output (about 1,000+ files) goes to node-local storage and is archived as one
# tarball under runs/live-policy/, because the home file system has a file-count quota.
# RUN_NAME (default sep05) names the report directory; a repeat uses RUN_NAME=sep05_rep2.
set -uo pipefail
hf_home="${HF_HOME:?Set HF_HOME to the cache holding the pinned model}"
plot="${PLOT_PYTHON:?Set PLOT_PYTHON to a Python with Matplotlib}"
cd "$(dirname "$0")/../.."
source environment/activate-cu129.sh  # sets its own HF_HOME; restore the caller's below
export HF_HOME="$hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
stamp=$(date +%Y%m%d-%H%M%S)
name="${RUN_NAME:-sep05}"
report=experiments/live_policy_recompute/$name
[ ! -e "$report" ] || { echo "$report exists; choose another RUN_NAME"; exit 1; }
out="${OUT_DIR:-/local/slurm-job-${SLURM_JOB_ID:?Run inside a Slurm GPU job or set OUT_DIR}/recompute-$name-$stamp}"
archive=runs/live-policy/recompute-$name-$stamp
mkdir -p "$(dirname "$out")"
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
archive_raw() {
  tar -C "$(dirname "$out")" -czf "$archive-$1.tar.gz" "$(basename "$out")" "$(basename "$out").log" \
    && echo "Archived raw run to $archive-$1.tar.gz"
}
echo "RUN $out $(date +%T)"
python scripts/live_policy_interleaved.py --output "$out" \
  --plan runs/plans/native-lru-probe-v2.json \
  --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
  --costs experiments/recovery_cost_profile/results.json \
  --heldout-trace "$trace/2026-09-05.jsonl.zst" \
  --calibration-exclude "$trace/2026-08-30.jsonl.zst" \
  --evaluation-exclude "$trace"/2026-09-0{1,2,3,4}.jsonl.zst \
  --frozen-workload-from runs/live-policy/marginal-window256-sep05-20261210-111135-a1 \
  --policies lru statevalue statevalue_oracle_no_end statevalue_oracle_eps20 statevalue_oracle_eps30 \
  --cpu-cache none --gpu-bytes 268435456 --policy-clock logical --arm-order counterbalanced \
  --seeds 42 43 44 > "$out.log" 2>&1 || { tail -20 "$out.log"; archive_raw failed; exit 1; }
echo "REPORT $(date +%T)"
"$plot" -m statevalue.profiling.live_interleaved --run "$out" --output "$report" \
  || { archive_raw failed; exit 1; }
archive_raw verified
# Every no-tier report so far, then both CPU-tier runs on the same frozen cohorts.
runs=()
for r in experiments/live_policy_recompute/sep05*/requests.csv; do
  suffix=$(basename "$(dirname "$r")"); suffix=${suffix#sep05}; runs+=(--run "Sep 5${suffix//_/ }, recompute" "$r")
done
python -m experiments.live_policy_oracle.scripts.path_decomposition "${runs[@]}" \
  --run "Sep 5, CPU tier" experiments/live_policy_oracle/noise_sep05/requests.csv \
  --run "Sep 5 rep2, CPU tier" experiments/live_policy_oracle/noise_sep05_rep2/requests.csv \
  --output experiments/live_policy_recompute/path_decomposition
echo "DONE $(date +%T)"
