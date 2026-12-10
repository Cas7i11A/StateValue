# Environment and session recovery

## Validated configuration

The CUDA 12.9 configuration was validated on an RTX A6000 under Slurm:

| Component | Recorded configuration |
|---|---|
| OS | RHEL 9.3, Linux x86_64 |
| GPU / driver | RTX A6000, approximately 48 GiB / 575.57.08 |
| CUDA toolkit | 12.9.86, `/usr/local/cuda-12.9` |
| Allocation used | One GPU, 4 CPUs, 16 GiB host RAM |
| Python / torch | 3.12.16 / 2.13.0+cu129 |
| vLLM / FlashInfer | 0.30.0+cu129 / 0.6.18.post1 |
| LMCache | 0.5.5, source-built for CUDA 12 |
| Model | Qwen/Qwen2.5-1.5B-Instruct, FP16 |
| Model/tokenizer revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |

These are recorded observations, not a claim about every new allocation.
GPU serving on an RTX PRO 6000 Blackwell has not been validated by these runs;
the previous LMCache build targets A6000 sm_86. Do not reuse the A6000 recovery
costs as measurements of a different GPU.

Use the existing shared-home environment on a new allocation:

```bash
cd ~/statevalue/StateValue
source environment/activate-cu129.sh
nvidia-smi
bash setup-cu129.sh --check
python -m unittest discover -s tests -v
```

Activation sets CUDA 12.9, the fixed model/tokenizer revision and the project
Hugging Face cache. It does not change GPU visibility. CPU tests include a
temporary localhost HTTP server; they need permission to open local sockets.
GPU import/FP16 checks alone do not establish end-to-end serving recovery.

## Fresh installation

On an allocated GPU node with `uv` in `~/.local/bin`, and no existing `.venv`:

```bash
bash setup-cu129.sh --gpu-only
bash setup-cu129.sh --lmcache
```

The first command refuses to replace an existing environment. The second adds
LMCache to the GPU environment. Manifests are
`environment/requirements-cu129.txt` and
`environment/requirements-cu129-working.txt`. LMCache builds from commit
`05a013b29da78cf2321b9b46ec5039dde2fb0bb0` with `LMCACHE_CUDA_MAJOR=12`.
Do not install drivers or use Ubuntu system-package commands on a managed
cluster node. Build jobs follow the allocated CPU count.

`setup.sh` and `environment/requirements-deploy.txt` retain the historical
CUDA 13.0 installation path. It requires a working driver, CUDA 13.0 toolkit,
build tools, curl, tee, coreutils and uv; `bash setup.sh --dry-run` shows the
commands, and `--check` validates that historical environment. The old GCP VM
walkthrough has been removed because it does not describe the active setup.

## Serving validation

The baseline guide explains how to generate a frozen plan. After that, run
these sequentially, using unused output names:

```bash
python scripts/baseline_run.py --plan runs/plans/native-lru-probe-v2.json \
  --gpu-kv-bytes 268435456 --cpu-cache none --expect pressure \
  --output runs/current-cu129/probe-no-cpu-new

python scripts/baseline_run.py --plan runs/plans/native-lru-probe-v2.json \
  --gpu-kv-bytes 268435456 --cpu-cache lmcache --expect pressure \
  --output runs/current-cu129/probe-cpu-new

python scripts/baseline_run.py --plan runs/plans/native-lru-probe-v2.json \
  --gpu-kv-bytes 12884901888 --cpu-cache lmcache --expect no-pressure \
  --output runs/current-cu129/probe-large-new
```

Read `summary.json`, `config.json`, and `services/*.log`. Actual GPU KV capacity
comes from the new startup log. The small CPU-enabled probe must show CPU
recovery; the large control must show GPU prefix reuse. The recorded A6000
probes all passed 5/5 requests with zero active preemptions; actual capacity
was 9,360 tokens for 256 MiB and 449,376 tokens for 12 GiB. The CPU probe
restored 4,096 tokens. These probes establish functionality, not repeatable
latency gains or exact block eviction order.

Services bind to loopback: LMCache data 5555, its HTTP API 8080, vLLM 8000.
Avoid overlapping runs. The runners stop only the services they own; for
manually started services, use Ctrl+C in their terminals.

## Exit and resume

Stop active experiments first. Exit the original interactive allocation shell,
or use `scancel YOUR_JOB_ID` from the login node. Do not reuse a job number from
old notes. An allocation cancellation also terminates tools running on its node.

Source, `.venv`, project caches, runs and slides in shared home survive allocation
exit. Files under `/local/slurm-job-*` may not. A previously used A6000 request
was:

```bash
srun --partition=burst --account=edu --qos=burst_interactive \
  --gres=gpu:a6000:1 --cpus-per-task=4 --mem=16G \
  --time=03:00:00 --pty bash
```

Allocation availability and account permissions may differ. After allocation,
activate and check the environment as above. Use fresh output directories;
historical results and source hashes describe the original measurement runs.

Local session/code/document backups are under `~/statevalue/checkpoints/`.
The full session archives omit Git metadata, environments and model/package
caches. They are local shared-home copies, not off-cluster or Git backups.
If recovery is needed, extract the selected archive into a **new** directory
for inspection rather than overwriting the working tree:

```bash
mkdir -p ~/statevalue/recovered-session
tar -xzf /path/to/selected-archive.tar.gz -C ~/statevalue/recovered-session
```

## References

- [vLLM GPU installation](https://docs.vllm.ai/en/v0.30.0/getting_started/installation/gpu/)
- [vLLM release assets](https://github.com/vllm-project/vllm/releases/tag/v0.30.0)
- [LMCache installation](https://docs.lmcache.ai/getting_started/installation.html)
