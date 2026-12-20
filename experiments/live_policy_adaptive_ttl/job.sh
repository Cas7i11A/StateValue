#!/usr/bin/env bash
# One adaptive TTL run on an A6000 node: fetch the pinned model and a
# plotting environment to node-local storage, then run run.sh.
#   Batch:        sbatch --export=ALL,DAY=sep05,TIER=off experiments/live_policy_adaptive_ttl/job.sh
#   Interactive:  DAY=sep05 TIER=off bash experiments/live_policy_adaptive_ttl/job.sh  (inside a GPU session)
#SBATCH --job-name=statevalue-adaptive-ttl
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=runs/live-policy/adaptive-ttl-job-%j.out
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$here/run.sh" ] || here="${SLURM_SUBMIT_DIR:?}/experiments/live_policy_adaptive_ttl"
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
"$here/run.sh"
