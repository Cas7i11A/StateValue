#!/usr/bin/env bash
# Extra offline screens for the sequence-model policy (whole chains, exact block replay), run
# in parallel inside one CPU job:
#   1. model-free and classic baselines (LRU-2, LFU, pace rule) on dev, test_std and test_fresh;
#   2. the sequence model refitted on another calibration day (Sep 1, 2 or 3) and on Aug 30,
#      tested on the Sep 4-5 cohorts (which exclude every session seen on earlier days);
#   3. a 14B projection: the Qwen2.5-14B recovery profile at the same token capacity
#      (1,755 MiB = 585 blocks), so placement is exact and only path costs change.
# Outputs: runs/sim/extra/*.json and *.txt, summary in runs/sim/extra/SUMMARY.txt.
#   sbatch experiments/policy_iteration/extra_job.sh     (from the repository root)
#SBATCH --job-name=statevalue-extra-screens
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=runs/sim/extra-screens-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1
py=.venv/bin/python
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
out=runs/sim/extra
costs14=experiments/recovery_cost_profile_larger/qwen2.5-14b/results.json
mkdir -p "$out"
echo "START $(date +%T) on $(hostname)"

for d in 2026-09-01 2026-09-02 2026-09-03; do
  [ -f "runs/sim/seq-$d.json" ] || $py -m experiments.policy_iteration.dump_sequences "runs/sim/seq-$d.json" "$trace/$d.jsonl.zst" &
done
wait
echo "SEQUENCES $(date +%T)"

dev_days="2026-09-01 2026-09-02 2026-09-03 2026-09-04"
{
  for d in $dev_days; do echo "baselines-dev-$d dev --set baselines --day $d"; done
  for s in test_std test_fresh; do echo "baselines-$s $s --set baselines"; done
  for d in 2026-08-30 2026-09-01 2026-09-02 2026-09-03; do
    for s in test_std test_fresh; do
      echo "calib-$d-$s $s --only lru,live_statevalue_seq --seq runs/sim/seq-$d.json"
    done
  done
  for d in $dev_days; do
    echo "q14b-dev-$d dev --only lru,statevalue,live_statevalue_seq,belady --costs $costs14 --gpu-mib 1755 --day $d"
  done
  for s in test_std test_fresh; do
    echo "q14b-$s $s --only lru,statevalue,live_statevalue_seq,belady --costs $costs14 --gpu-mib 1755"
  done
} > "$out/tasks.txt"

run_task() {
  name=$1; shift
  if .venv/bin/python -m experiments.policy_iteration.screen "runs/sim/extra/$name.json" "$@" --chains \
       > "runs/sim/extra/$name.txt" 2>&1; then
    echo "ok $name $(date +%T)"
  else
    echo "FAILED $name (see runs/sim/extra/$name.txt)"
  fi
}
export -f run_task
xargs -P 12 -L 1 bash -c 'run_task "$@"' _ < "$out/tasks.txt"
echo "SCREENS $(date +%T)"

$py -m experiments.policy_iteration.summarize_extra "$out" > "$out/SUMMARY.txt" 2>&1
echo "DONE $(date +%T)"
