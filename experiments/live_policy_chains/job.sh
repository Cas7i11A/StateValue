#!/usr/bin/env bash
# Whole tool-chain replay, September 5 and 4, both CPU tier settings, on an A6000 node: fetch the
# pinned model and a plotting environment to node-local storage, then run run.sh four times.
#   Batch:        sbatch experiments/live_policy_chains/job.sh   (from the repository root)
#   Interactive:  bash experiments/live_policy_chains/job.sh     (inside a GPU session)
#SBATCH --job-name=statevalue-chains
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:30:00
#SBATCH --output=runs/live-policy/chains-job-%j.out
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$here/run.sh" ] || here="${SLURM_SUBMIT_DIR:?}/experiments/live_policy_chains"
cd "$here/../.."
source environment/activate-cu129.sh
node_dir="/local/slurm-job-${SLURM_JOB_ID:?Run inside a Slurm GPU job}"
export HF_HOME="$node_dir/statevalue-hf"
echo "SETUP $(date +%T)"
python environment/fetch_model.py
plot="$node_dir/statevalue-plot-venv"
export PATH="$HOME/.local/bin:$PATH"
[ -x "$plot/bin/python" ] || uv venv -q --python "$PWD/.venv/bin/python" "$plot"
UV_CACHE_DIR="$node_dir/uv-cache" uv pip install -q --link-mode copy --python "$plot/bin/python" matplotlib
export PLOT_PYTHON="$plot/bin/python" MPLCONFIGDIR="$node_dir/statevalue-mpl"
status=0
DAY=2026-09-05 CPU_CACHE=lmcache RUN_NAME=sep05_tier_on "$here/run.sh" || status=1
DAY=2026-09-05 CPU_CACHE=none RUN_NAME=sep05_tier_off "$here/run.sh" || status=1
DAY=2026-09-04 CPU_CACHE=lmcache RUN_NAME=sep04_tier_on "$here/run.sh" || status=1
DAY=2026-09-04 CPU_CACHE=none RUN_NAME=sep04_tier_off "$here/run.sh" || status=1
exit $status
