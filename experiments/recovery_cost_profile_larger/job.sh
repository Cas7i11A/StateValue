#!/usr/bin/env bash
# Recovery-cost profile (keep / restore from CPU / recompute) for larger Qwen2.5 models on one A6000.
# Same procedure and frozen token IDs as experiments/recovery_cost_profile (1.5B); the GPU KV budget is
# scaled so each model holds about the same number of tokens. Models run one after another; one failing
# does not stop the next. Raw runs go to node-local storage and are archived as one tarball each.
#   sbatch experiments/recovery_cost_profile_larger/job.sh
#SBATCH --job-name=statevalue-cost-larger
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=runs/recovery-profile/larger-job-%j.out
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$here/make_plan.py" ] || here="${SLURM_SUBMIT_DIR:?}/experiments/recovery_cost_profile_larger"
cd "$here/../.."
source environment/activate-cu129.sh
node_dir="/local/slurm-job-${SLURM_JOB_ID:?Run inside a Slurm GPU job}"
mkdir -p "$node_dir"
export HF_HOME="$node_dir/hf" VLLM_CACHE_ROOT="$node_dir/vllm-cache" TRITON_CACHE_DIR="$node_dir/triton"
export PYTHONDONTWRITEBYTECODE=1
models="${MODELS:-Qwen/Qwen2.5-14B-Instruct@cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28}"
gpu_csv() { nvidia-smi --query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,memory.total --format=csv > "$1"; }
echo "NODE $(hostname) $(date +%T)"; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
for spec in $models; do
  model="${spec%@*}"; revision="${spec#*@}"
  short=$(echo "${model#*/}" | tr 'A-Z' 'a-z' | sed 's/-instruct$//')
  report="$here/$short"
  if [ -e "$report" ]; then echo "SKIP $short: $report exists"; continue; fi
  stamp=$(date +%Y%m%d-%H%M%S); out="$node_dir/profile-$short-$stamp"
  echo "=== $model $revision $(date +%T)"
  unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
  python - "$model" "$revision" <<'PY' || { echo "FAIL download $model"; continue; }
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
path = snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=8,
                         allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "tokenizer*"])
print(f"DOWNLOADED {path} in {time.time() - t:.0f}s", flush=True)
PY
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  plan="$node_dir/plan-$short.json"
  gpu_bytes=$(python "$here/make_plan.py" runs/plans/native-lru-probe-v2.json "$model" "$revision" "$plan") \
    || { echo "FAIL plan $model"; continue; }
  echo "GPU KV bytes $gpu_bytes"
  gpu_csv "$out.hardware-before.csv"
  STATEVALUE_MODEL="$model" python scripts/action_demo.py --plan "$plan" --output "$out" --profile \
    --gpu-kv-bytes "$gpu_bytes" --wait-timeout 120 > "$out.log" 2>&1
  status=$?
  gpu_csv "$out/hardware-after.csv"; command mv -f "$out.hardware-before.csv" "$out/hardware-before.csv"
  tail -5 "$out.log"
  tar -C "$node_dir" -czf "runs/recovery-profile/profile-$short-$stamp.tar.gz" "$(basename "$out")" "$(basename "$out").log" \
    && echo "ARCHIVED runs/recovery-profile/profile-$short-$stamp.tar.gz"
  if [ $status -ne 0 ]; then echo "FAIL profile $model (exit $status)"; tail -30 "$out"/services/vllm-*.log 2>/dev/null; continue; fi
  python scripts/recovery_profile_report.py --run "$out" --output "$report" --no-plots \
    && echo "REPORT $report" || echo "FAIL report $model"
  rm -rf "$HF_HOME/hub/models--${model/\//--}"
done
python "$here/compare.py" || true
echo "DONE $(date +%T)"
