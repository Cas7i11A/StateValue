#!/usr/bin/env bash
# Run on the StateValue VM. Services stay in the foreground.
# Usage: bash statevalue.sh {lmcache|vllm|health|smoke}
# Optional: STATEVALUE_DIR=/path/to/statevalue bash statevalue.sh lmcache
set -euo pipefail

action="${1:-help}"
project_dir="${STATEVALUE_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"

usage() {
  cat <<'EOF'
Usage: bash statevalue.sh {lmcache|vllm|health|smoke}

Terminal A: bash statevalue.sh lmcache
Terminal B: bash statevalue.sh vllm
Terminal C: bash statevalue.sh health
Terminal C: bash statevalue.sh smoke

Start the GCP VM and connect via SSH first.
Wait for LMCache to start before starting vLLM.
Run health until it reports HTTP 200 before running experiments.
Stop vLLM with Ctrl+C, then stop LMCache with Ctrl+C.
Finally stop the VM in GCP; closing SSH does not stop the VM.
Smoke uses scripts/tool_gap_harness.py.
LMCache and vLLM output is shown in the terminal and saved under logs/.
Override the project directory with STATEVALUE_DIR if needed.
Set STATEVALUE_KV_CACHE_BYTES to bound the vLLM KV pool (e.g. 268435456).
Set STATEVALUE_LOG_DIR to save service logs in a specific experiment directory.
Set STATEVALUE_CPU_CACHE=none for GPU prefix caching without LMCache (default: lmcache).
Set STATEVALUE_MODEL to serve another model (default: Qwen/Qwen2.5-1.5B-Instruct).
Set STATEVALUE_CPU_CACHE_GB to size the LMCache CPU tier in GiB (default: 4).
EOF
}

case "$action" in
  help|-h|--help) usage; exit 0 ;;
  lmcache|vllm|health|smoke) ;;
  *) usage >&2; exit 2 ;;
esac

check_health() {
  local code
  if ! code=$(curl --silent --show-error --output /dev/null \
    --write-out '%{http_code}' --connect-timeout 3 --max-time 10 \
    http://127.0.0.1:8000/health); then
    echo 'Health check failed. Check the vLLM terminal.' >&2
    return 1
  fi
  if [[ "$code" != 200 ]]; then
    echo "Not ready: HTTP $code" >&2
    return 1
  fi
  echo 'Ready: HTTP 200'
}

if [[ "$action" == health ]]; then
  check_health
  exit 0
fi

if [[ ! -f "$project_dir/.venv/bin/activate" ]]; then
  echo "Missing virtual environment: $project_dir/.venv" >&2
  exit 1
fi
cd "$project_dir"
source .venv/bin/activate
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"

if [[ "$action" == lmcache || "$action" == vllm ]]; then
  log_dir="${STATEVALUE_LOG_DIR:-$project_dir/logs}"
  mkdir -p "$log_dir"
  log_file=$(mktemp "$log_dir/${action}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.log")
  # Keep exec below: the service remains the foreground process and receives
  # Ctrl+C directly. Let tee drain the pipe even when the terminal sends SIGINT.
  exec > >(trap '' INT; exec tee -a "$log_file") 2>&1
  export PYTHONUNBUFFERED=1
  echo "Log: $log_file (UTC filename)"
fi

case "$action" in
  lmcache)
    exec lmcache server \
      --host 127.0.0.1 \
      --port 5555 \
      --http-host 127.0.0.1 \
      --l1-size-gb "${STATEVALUE_CPU_CACHE_GB:-4}" \
      --eviction-policy LRU \
      --chunk-size 16
    ;;
  vllm)
    kv_args=()
    revision_args=()
    connector_args=()
    case "${STATEVALUE_CPU_CACHE:-lmcache}" in
      lmcache)
        connector_args=(--kv-transfer-config '{
          "kv_connector": "LMCacheMPConnector",
          "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
          "kv_role": "kv_both",
          "kv_connector_extra_config": {
            "lmcache.mp.host": "127.0.0.1",
            "lmcache.mp.port": 5555
          }
        }')
        ;;
      none) echo 'CPU cache disabled; GPU prefix caching remains enabled.' ;;
      *) echo 'STATEVALUE_CPU_CACHE must be lmcache or none.' >&2; exit 2 ;;
    esac
    if [[ -n "${STATEVALUE_MODEL_REVISION:-}" ]]; then
      revision_args=(--revision "$STATEVALUE_MODEL_REVISION" --tokenizer-revision "$STATEVALUE_MODEL_REVISION")
    fi
    if [[ -n "${STATEVALUE_KV_CACHE_BYTES:-}" ]]; then
      if [[ ! "$STATEVALUE_KV_CACHE_BYTES" =~ ^[1-9][0-9]*$ ]]; then
        echo 'STATEVALUE_KV_CACHE_BYTES must be a positive integer in bytes.' >&2
        exit 2
      fi
      kv_args=(--kv-cache-memory-bytes "$STATEVALUE_KV_CACHE_BYTES")
      echo "GPU KV pool: $STATEVALUE_KV_CACHE_BYTES bytes"
    fi
    export VLLM_USE_FLASHINFER_SAMPLER=1
    exec vllm serve "${STATEVALUE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
      --host 127.0.0.1 \
      --port 8000 \
      --dtype half \
      --max-model-len 8192 \
      --gpu-memory-utilization 0.7 \
      --enable-prefix-caching \
      "${kv_args[@]}" \
      "${revision_args[@]}" \
      "${connector_args[@]}"
    ;;
  smoke)
    check_health
    harness=scripts/tool_gap_harness.py
    if [[ ! -f "$harness" ]]; then
      echo 'Missing scripts/tool_gap_harness.py in the project directory.' >&2
      exit 1
    fi
    mkdir -p runs
    output="runs/smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    if [[ -e "$output" ]]; then
      echo "Output already exists: $output" >&2
      exit 1
    fi
    echo "Output: $output"
    exec python "$harness" \
      --clients 4 \
      --rounds 3 \
      --gap-seconds 2 \
      --prefix-lines 32 \
      --max-tokens 64 \
      --output "$output"
    ;;
esac
