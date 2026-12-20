#!/usr/bin/env bash
# Held-out Sep 5 policy replay on Qwen2.5-14B, one A6000. Same frozen cohorts, return model and
# adaptive-TTL calibration as experiments/live_policy_adaptive_ttl (1.5B); costs come from the 14B
# profile in experiments/recovery_cost_profile_larger. GPU and CPU budgets are scaled by KV per token
# (6.86x) so both tiers hold the same number of tokens as in the 1.5B runs.
#   sbatch --export=ALL,TIER=on  experiments/live_policy_14b/job.sh
#   sbatch --export=ALL,TIER=off experiments/live_policy_14b/job.sh
#SBATCH --job-name=statevalue-14b-replay
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=runs/live-policy/14b-replay-job-%j.out
#SBATCH --signal=B:USR1@300
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$here/job.sh" ] || here="${SLURM_SUBMIT_DIR:?}/experiments/live_policy_14b"
cd "$here/../.."
tier="${TIER:?Set TIER=on or off}"
case "$tier" in on) cpu=lmcache ;; off) cpu=none ;; *) echo "TIER must be on or off"; exit 1 ;; esac
model=Qwen/Qwen2.5-14B-Instruct; revision=cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8
gpu_bytes=1840250880      # 9,360 tokens at 192 KiB, as 256 MiB holds for 1.5B
export STATEVALUE_CPU_CACHE_GB=28  # 4 GiB x 6.86 (KV per token 192 / 28 KiB), rounded up
name="sep05_tier_$tier"; report="$here/$name"
[ ! -e "$report" ] || { echo "$report exists; move it before rerunning"; exit 1; }
source environment/activate-cu129.sh
node_dir="/local/slurm-job-${SLURM_JOB_ID:?Run inside a Slurm GPU job}"
mkdir -p "$node_dir"
export HF_HOME="$node_dir/hf" VLLM_CACHE_ROOT="$node_dir/vllm-cache" TRITON_CACHE_DIR="$node_dir/triton"
export PYTHONDONTWRITEBYTECODE=1
echo "SETUP $(hostname) $(date +%T)"
python - "$model" "$revision" <<'PY' || { echo "FAIL download"; exit 1; }
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=8,
                  allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "tokenizer*"])
print(f"DOWNLOADED in {time.time() - t:.0f}s", flush=True)
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
plan14="$node_dir/plan-14b.json"
python experiments/recovery_cost_profile_larger/make_plan.py runs/plans/native-lru-probe-v2.json \
  "$model" "$revision" "$plan14" >/dev/null || { echo "FAIL plan"; exit 1; }
plot="$node_dir/plot-venv"
export PATH="$HOME/.local/bin:$PATH"
uv venv -q --python "$PWD/.venv/bin/python" "$plot" \
  && UV_CACHE_DIR="$node_dir/uv-cache" uv pip install -q --link-mode copy --python "$plot/bin/python" matplotlib \
  || { echo "FAIL plot venv"; exit 1; }
export MPLCONFIGDIR="$node_dir/mpl" VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
stamp=$(date +%Y%m%d-%H%M%S)
out="$node_dir/replay-14b-$name-$stamp"; archive=runs/live-policy/replay-14b-$name-$stamp
log="$archive.log"   # shared storage, so progress is visible from the login node
archive_raw() {
  tar -C "$node_dir" -czf "$archive-$1.tar.gz" "$(basename "$out")" \
    && echo "Archived raw run to $archive-$1.tar.gz (log: $log)"
}
# Slurm sends USR1 five minutes before the time limit: keep whatever was measured.
trap 'echo "TIME LIMIT NEAR $(date +%T)"; archive_raw partial; kill "$pid" 2>/dev/null; exit 1' USR1
echo "RUN $out $(date +%T)"
python scripts/live_policy_interleaved.py --output "$out" \
  --plan runs/plans/native-lru-probe-v2.json --model-from "$plan14" \
  --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
  --costs experiments/recovery_cost_profile_larger/qwen2.5-14b/results.json \
  --heldout-trace "$trace/2026-09-05.jsonl.zst" \
  --calibration-exclude "$trace/2026-08-30.jsonl.zst" \
  --evaluation-exclude "$trace"/2026-09-0{1,2,3,4}.jsonl.zst \
  --frozen-workload-from runs/live-policy/marginal-window256-sep05-20261210-111135-a1 \
  --adaptive-ttl-trace "$trace/2026-08-30.jsonl.zst" --fixed-ttl 10 \
  --policies lru adaptive_ttl statevalue statevalue_oracle_no_end \
  --cpu-cache "$cpu" --gpu-bytes "$gpu_bytes" --policy-clock logical --arm-order counterbalanced \
  --seeds 42 43 44 > "$log" 2>&1 &
pid=$!
wait "$pid" || { tail -30 "$log"; archive_raw failed; exit 1; }
echo "REPORT $(date +%T)"
"$plot/bin/python" -m statevalue.profiling.live_interleaved --run "$out" --output "$report" \
  || { archive_raw failed; exit 1; }
archive_raw verified
python -m experiments.live_policy_oracle.scripts.path_decomposition \
  --run "Sep 5, tier $tier, 14B" "$report/requests.csv" --output "$report/path_decomposition"
echo "DONE $(date +%T)"
