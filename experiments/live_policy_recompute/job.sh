#!/usr/bin/env bash
# One-command recompute experiment on an A6000 node: fetch the pinned model and a
# plotting environment to node-local storage, then run run.sh.
#   Batch:        sbatch experiments/live_policy_recompute/job.sh   (from the repository root)
#   Interactive:  bash experiments/live_policy_recompute/job.sh     (inside a GPU session)
#SBATCH --job-name=statevalue-recompute
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=runs/live-policy/recompute-job-%j.out
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$here/run.sh" ] || here="${SLURM_SUBMIT_DIR:?}/experiments/live_policy_recompute"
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
