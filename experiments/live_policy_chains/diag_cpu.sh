#!/usr/bin/env bash
# Diagnostic for the tier-on stall (README, "Tier on does not"): the same small tier-on replay
# (Sep 4, cohort 42, LRU only, whole chains) run three times in one job on one node, with the
# driver, the in-process vLLM engine and the LMCache server confined to 4 CPUs, then given 12,
# then 4 again. A per-second sampler records CPU use per process and thread.
# Raw output is archived as runs/live-policy/diag-cpu-<stamp>.tar.gz.
# Not run: job 14537002 was cancelled once the Sep 5 tier-on replay, given 12 CPUs, stalled as before
# (see README.md, September 5).
#   sbatch experiments/live_policy_chains/diag_cpu.sh
#SBATCH --job-name=statevalue-diag-cpu
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --output=runs/live-policy/diag-cpu-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source environment/activate-cu129.sh
node_dir="/local/slurm-job-${SLURM_JOB_ID:?Run inside a Slurm GPU job}"
export HF_HOME="$node_dir/statevalue-hf"
echo "SETUP $(date +%T) node=$(hostname)"
python environment/fetch_model.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
allowed=$(python -c "import os; print(','.join(map(str, sorted(os.sched_getaffinity(0)))))")
echo "allowed cpus: $allowed"
four=$(echo "$allowed" | cut -d, -f1-4)
stamp=$(date +%Y%m%d-%H%M%S)
root="$node_dir/diag-cpu-$stamp"
mkdir -p "$root"
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
for phase in a-cpu4:$four b-cpu12:$allowed c-cpu4:$four; do
  name=${phase%%:*}; cpus=${phase#*:}
  out="$root/$name"
  echo "RUN $name cpus=$cpus $(date +%T)"
  taskset -c "$cpus" python scripts/live_policy_interleaved.py --output "$out" \
    --plan runs/plans/native-lru-probe-v2.json \
    --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
    --costs experiments/recovery_cost_profile/results.json \
    --heldout-trace "$trace/2026-09-04.jsonl.zst" \
    --calibration-exclude "$trace/2026-08-30.jsonl.zst" \
    --evaluation-exclude "$trace"/2026-09-0{1,2,3}.jsonl.zst \
    --steps-per-session 0 --policies lru \
    --cpu-cache lmcache --gpu-bytes 268435456 --policy-clock logical --arm-order counterbalanced \
    --seeds 42 > "$out.log" 2>&1 &
  run=$!
  python experiments/live_policy_chains/cpu_sampler.py "$run" "$out.cpu.csv" &
  wait "$run"; status=$?
  wait
  echo "END $name status=$status $(date +%T)"
done
tar -C "$node_dir" -czf "runs/live-policy/diag-cpu-$stamp.tar.gz" \
  --exclude='*/cpu-requests' "$(basename "$root")" && echo "Archived runs/live-policy/diag-cpu-$stamp.tar.gz"
echo "DONE $(date +%T)"
