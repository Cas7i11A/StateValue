#!/usr/bin/env bash
# Whole tool-chain replay on an A6000 node: fetch the pinned model and a plotting environment to
# node-local storage, then run run.sh. One run takes 1-2 hours (each request decodes 32 tokens, about
# 0.55 s of wall time), so submit one job per day and tier setting, from the repository root:
#   sbatch -J chains-sep05-on  --time=02:30:00 --export=ALL,DAY=2026-09-05,CPU_CACHE=lmcache,RUN_NAME=sep05_tier_on  experiments/live_policy_chains/job.sh
#   sbatch -J chains-sep05-off --time=02:30:00 --export=ALL,DAY=2026-09-05,CPU_CACHE=none,RUN_NAME=sep05_tier_off experiments/live_policy_chains/job.sh
#   sbatch -J chains-sep04-on  --time=01:45:00 --export=ALL,DAY=2026-09-04,CPU_CACHE=lmcache,RUN_NAME=sep04_tier_on  experiments/live_policy_chains/job.sh
#   sbatch -J chains-sep04-off --time=01:45:00 --export=ALL,DAY=2026-09-04,CPU_CACHE=none,RUN_NAME=sep04_tier_off experiments/live_policy_chains/job.sh
# Interactive: DAY=... CPU_CACHE=... RUN_NAME=... bash experiments/live_policy_chains/job.sh (inside a GPU session)
#SBATCH --job-name=statevalue-chains
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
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
: "${DAY:?Set DAY, CPU_CACHE and RUN_NAME (see the header)}" "${CPU_CACHE:?}" "${RUN_NAME:?}"
"$here/run.sh"
