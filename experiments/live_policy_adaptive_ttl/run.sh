#!/usr/bin/env bash
# Adaptive TTL against LRU, fixed TTL, Mean-duration, StateValue and known returns (see README.md).
# DAY=sep04|sep05 picks the held-out day and its frozen cohorts; TIER=on|off sets the 4 GiB
# LMCache CPU tier. The report goes to experiments/live_policy_adaptive_ttl/${DAY}_tier_${TIER}.
# Needs: the pinned Qwen2.5-1.5B snapshot under $HF_HOME and a Python with Matplotlib in $PLOT_PYTHON.
# Raw output goes to node-local storage and is archived as one tarball under runs/live-policy/,
# because the home file system has a file-count quota.
set -uo pipefail
hf_home="${HF_HOME:?Set HF_HOME to the cache holding the pinned model}"
plot="${PLOT_PYTHON:?Set PLOT_PYTHON to a Python with Matplotlib}"
day="${DAY:?Set DAY=sep04 or sep05}"; tier="${TIER:?Set TIER=on or off}"
cd "$(dirname "$0")/../.."
source environment/activate-cu129.sh  # sets its own HF_HOME; restore the caller's below
export HF_HOME="$hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
case "$day" in
  sep05) heldout=2026-09-05; excluded=("$trace"/2026-09-0{1,2,3,4}.jsonl.zst)
         frozen=runs/live-policy/marginal-window256-sep05-20261210-111135-a1 ;;
  sep04) heldout=2026-09-04; excluded=("$trace"/2026-09-0{1,2,3}.jsonl.zst)
         frozen=runs/live-policy/heldout-four-01 ;;
  *) echo "DAY must be sep04 or sep05"; exit 1 ;;
esac
case "$tier" in on) cpu=lmcache ;; off) cpu=none ;; *) echo "TIER must be on or off"; exit 1 ;; esac
name="${day}_tier_${tier}"
report=experiments/live_policy_adaptive_ttl/$name
[ ! -e "$report" ] || { echo "$report exists; move it before rerunning"; exit 1; }
stamp=$(date +%Y%m%d-%H%M%S)
out="${OUT_DIR:-/local/slurm-job-${SLURM_JOB_ID:?Run inside a Slurm GPU job or set OUT_DIR}/adaptive-ttl-$name-$stamp}"
archive=runs/live-policy/adaptive-ttl-$name-$stamp
mkdir -p "$(dirname "$out")"
archive_raw() {
  tar -C "$(dirname "$out")" -czf "$archive-$1.tar.gz" "$(basename "$out")" "$(basename "$out").log" \
    && echo "Archived raw run to $archive-$1.tar.gz"
}
echo "RUN $out $(date +%T)"
python scripts/live_policy_interleaved.py --output "$out" \
  --plan runs/plans/native-lru-probe-v2.json \
  --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
  --costs experiments/recovery_cost_profile/results.json \
  --heldout-trace "$trace/$heldout.jsonl.zst" \
  --calibration-exclude "$trace/2026-08-30.jsonl.zst" \
  --evaluation-exclude "${excluded[@]}" \
  --frozen-workload-from "$frozen" \
  --mean-waits-from runs/live-policy/four-logical-02/config.json \
  --adaptive-ttl-trace "$trace/2026-08-30.jsonl.zst" --fixed-ttl 10 \
  --policies lru fixed_ttl adaptive_ttl mean_duration statevalue statevalue_oracle_no_end \
  --cpu-cache "$cpu" --gpu-bytes 268435456 --policy-clock logical --arm-order counterbalanced \
  --seeds 42 43 44 > "$out.log" 2>&1 || { tail -20 "$out.log"; archive_raw failed; exit 1; }
echo "REPORT $(date +%T)"
"$plot" -m statevalue.profiling.live_interleaved --run "$out" --output "$report" \
  || { archive_raw failed; exit 1; }
archive_raw verified
python -m experiments.live_policy_oracle.scripts.path_decomposition \
  --run "${day/sep0/Sep }, tier $tier" "$report/requests.csv" --output "$report/path_decomposition"
echo "DONE $(date +%T)"
