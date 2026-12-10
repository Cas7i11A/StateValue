# Source from any directory: source /path/to/StateValue/environment/activate-cu129.sh
_statevalue_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export STATEVALUE_DIR="$_statevalue_root"
export CUDA_HOME=/usr/local/cuda-12.9
source "$_statevalue_root/.venv/bin/activate"
export PATH="$CUDA_HOME/bin:$PATH"
export HF_HOME="$_statevalue_root/.cache/huggingface"
export STATEVALUE_MODEL_REVISION=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TORCH_CUDA_ARCH_LIST=8.6
unset _statevalue_root
