#!/usr/bin/env bash
# Create .venv (Python 3.12, vLLM 0.30, CUDA 12.9) on a GPU node; --lmcache also builds LMCache 0.5.5,
# --check only verifies an existing environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PATH="$HOME/.local/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
mode=${1:---gpu-only}
case "$mode" in
  --gpu-only|--lmcache|--check) ;;
  *) echo 'Usage: bash setup.sh [--gpu-only|--lmcache|--check]' >&2; exit 2 ;;
esac
command -v uv >/dev/null
nvidia-smi
"$CUDA_HOME/bin/nvcc" --version
if [[ "$mode" == --gpu-only ]]; then
  [[ ! -e .venv ]] || { echo '.venv exists; use --check or --lmcache.' >&2; exit 1; }
  uv venv --seed --python 3.12.16 .venv
  uv pip install --python .venv/bin/python --torch-backend cu129 -r environment/requirements-cu129.txt
fi
source environment/activate-cu129.sh
if [[ "$mode" == --lmcache ]]; then
  src=.cache/LMCache-v0.5.5
  if [[ ! -d "$src" ]]; then
    git clone --depth 1 --branch v0.5.5 https://github.com/LMCache/LMCache.git "$src"
  fi
  [[ "$(git -C "$src" rev-parse HEAD)" == 05a013b29da78cf2321b9b46ec5039dde2fb0bb0 ]] || {
    echo 'Unexpected LMCache source revision.' >&2; exit 1;
  }
  uv pip install --python .venv/bin/python -c environment/requirements-cu129-working.txt -r "$src/requirements/build.txt"
  # Avoid a build-isolated torch or a prebuilt CUDA 13 LMCache wheel.
  LMCACHE_CUDA_MAJOR=12 NVCC_THREADS=1 \
    uv pip install --python .venv/bin/python -c environment/requirements-cu129-working.txt --no-build-isolation "$src"
fi
uv pip check --python .venv/bin/python
check_args=()
if .venv/bin/python -c 'from importlib.metadata import version; version("lmcache")' >/dev/null 2>&1; then
  check_args=(--lmcache)
fi
.venv/bin/python environment/verify_cu129.py "${check_args[@]}"
mkdir -p logs
record=$(mktemp -d logs/setup-cu129-XXXXXXXX)
uv pip freeze --python .venv/bin/python > "$record/installed-requirements.txt"
nvidia-smi > "$record/nvidia-smi.txt"
"$CUDA_HOME/bin/nvcc" --version > "$record/nvcc.txt"
echo "Runtime checked. Record: $record."
