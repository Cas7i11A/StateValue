#!/usr/bin/env bash
# Smoke test: checks the installation and the analysis pipeline. From the repository root:
#   bash scripts/smoke_test.sh
# On a GPU node it first checks the pinned CUDA runtime (verify_cu129.py: package versions, an FP16
# matmul, the vLLM and LMCache extension imports). Everywhere it runs the CPU unit tests and
# regenerates the central result from the committed reports, comparing it with the paper.
# Expected last line: SMOKE TEST PASSED. Runtime: a few seconds without a GPU, about a minute with one.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-.venv/bin/python}
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  source environment/activate-cu129.sh
  args=()
  "$py" -c 'from importlib.metadata import version; version("lmcache")' >/dev/null 2>&1 && args=(--lmcache)
  "$py" environment/verify_cu129.py "${args[@]}"
else
  echo "No GPU visible: skipping the CUDA runtime check (run on a GPU node to include it)."
fi
"$py" -m unittest discover -s tests
"$py" experiments/live_policy_chains/central_result.py --check
"$py" scripts/make_manifest.py --check
echo "SMOKE TEST PASSED"
