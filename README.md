# StateValue

**Value-based KV retention across agent tool gaps.**

The project studies when to retain idle KV state on GPU, use a CPU copy, or
discard it before an agent's next LLM request. It reuses vLLM and LMCache for
inference and cache storage.

## Status

- Native vLLM block-LRU baseline with an optional 4 GiB LMCache CPU tier.
- Validated retain/offload/discard execution for one isolated prefix. Control
  is global; retain does not pin, and offload uses an existing CPU copy.
- Repeated GPU/CPU/recompute recovery profiling and real-trace waiting analysis.
- StateValue probability lookup and pressure-triggered offline decision planner.
  Tool/history prediction improves the exploratory session-held-out Brier score,
  but does not imply better placement.
- Offline LRU/StateValue comparison with enforced GPU/CPU budgets, active-state
  protection, source-session folds and fresh-offload cost sensitivity. The first
  workload is a boundary case: LRU already hits almost every returning prefix.
- Real A6000 end-to-end GPU-only policy pilot: StateValue changes the actual
  zero-reference block eviction order in an owned vLLM engine. Native LRU,
  favorable/reverse-return pressure cases and a fitting control were measured
  with ten paired rounds after warmups. General shared-block control is unfinished.
- CPU-enabled live comparison adds a matched 4 GiB LMCache tier and an
  always-offload reference, with GPU/CPU source counters and completed-transfer
  logs. Offload uses confirmed write-through copies.
- Interleaved 16-session GPU/CPU comparison across two prefix-length mixes and
  three seeds: [results and figure](experiments/live_policy_mixed/README.md).
  The frozen StateValue policy did not improve return TTFT in this controlled test.
- Fixed TTL and mean duration baselines share the offline and live policy
  interfaces. See the [four-policy offline results](experiments/offline_baselines/README.md).
- [Four-policy live comparison](experiments/live_policy_four/README.md) uses a
  shared logical clock and calibrates both waiting models on FreeInference.
- [Mixed-length retest](experiments/live_policy_mixed_retest/README.md) reproduced
  cache placement, with a reversal in the aggregate return TTFT difference.
- [Both-order retest](experiments/live_policy_counterbalanced/README.md) records
  engine timing and reproduces cache placement across all return requests.
- [Size normalization ablation](experiments/live_policy_size_ablation/README.md)
  shifts GPU reuse to long prefixes while increasing returns that need CPU restoration.
- [Elapsed-time ablation](experiments/live_policy_elapsed_ablation/README.md)
  compares age-conditioned and fixed tool probabilities at the same KV size divisor.
- [Held-out trace replay](experiments/live_policy_heldout_trace/README.md) uses observed
  waits and reconstructed prefixes. StateValue reduces CPU restores, with higher
  measured return TTFT than LRU.
- [Partial recovery sweep](experiments/live_policy_recovery_sweep/README.md)
  measures phase timing from a one-block CPU restore to a full prefix restore.
- [Whole-prefix bonus validation](experiments/live_policy_full_prefix/README.md)
  compares a first-eviction bonus against original StateValue and LRU on fresh sessions.
- [Final held-out budget comparison](experiments/live_policy_final_budget/README.md)
  replays the same September 3 sessions at 256 and 512 MiB GPU KV.
- [Four-policy held-out comparison](experiments/live_policy_heldout_four/README.md)
  compares both calibrated strategies and Fixed TTL with native LRU on September 4.
- [Mean-duration replication](experiments/live_policy_mean_duration_replication/README.md)
  repeats the pooled p95 ranking but finds more restores on September 5.
- General shared-block-safe control, demand-triggered CPU admission and
  concurrent trace replay remain unfinished.

## Quick start

Run from `~/statevalue/StateValue`. The working environment lives in `.venv`.

```bash
source environment/activate-cu129.sh
python scripts/statevalue_policy.py --help
python -m unittest discover -s tests -v
```

GPU work requires a Slurm GPU allocation and `bash setup-cu129.sh --check`.
The recorded recovery measurements used an RTX A6000; a different GPU needs
fresh validation and cost profiling. See the environment guide below.

For manual serving, use separate terminals after activation:

```bash
bash statevalue.sh lmcache
bash statevalue.sh vllm
bash statevalue.sh health
bash statevalue.sh smoke
```

Experiment runners start and stop their own services. Use a fresh output
directory for each run and avoid overlapping services on ports 5555/8000/8080.

## Documentation

| Guide | Contents |
|---|---|
| [Environment](docs/environment.md) | CUDA 12.9 setup, validation, Slurm exit/resume, backups |
| [Baseline](docs/baseline.md) | Frozen workloads, native LRU, CPU-tier ablation, acceptance |
| [Cache actions](docs/cache-actions.md) | Execution semantics, isolation, functional demo |
| [Profiling](docs/profiling.md) | Recovery latency and waiting-gap experiment commands |
| [StateValue policy](docs/statevalue-policy.md) | Features, formulas, planner, forecast diagnostic, limitations |

## Project layout

```text
statevalue/           Implementation package
  baselines/         Workloads, native LRU runner and comparisons
  cache/             Retain/offload/discard execution
  demos/             Action and recovery trials
  policies/          StateValue lookup and pressure planner
  profiling/         Waiting-gap and recovery-cost analysis
  workloads/         Trace conversion and HTTP replay
  simulation/        Offline event replay, policy comparison and reports
  paths.py           Project root and runtime-source snapshots
scripts/             Python command entry points
tests/               Unit and CPU integration tests
docs/                Five maintained guides
environment/         Verification scripts and environment records
experiments/         Compact results, reports and figures
presentation/        Slides, speaker notes and builders
data/                Local raw traces; ignored by Git
runs/                Raw experiment outputs; ignored by Git
```

Use `python scripts/baseline_run.py ...` and the equivalent `scripts/` entry
points for other commands. Keep both `statevalue/` and `scripts/` when deploying.
New runs snapshot the full runtime package hierarchy under `source/`.

## Results and presentation

- [Final report](presentation/StateValue_Final_Report.pdf) and [evaluation reproduction](docs/final-evaluation.md)
- [Baseline acceptance](experiments/native_lru_cpu_cache.md)
- [CPU-tier comparison](experiments/cpu_cache_ablation.md)
- [Three-action validation](experiments/three_action_demo.md)
- [Recovery costs](experiments/recovery_cost_profile/README.md)
- [Waiting-gap analysis](experiments/wait_gap_profile/README.md)
- [Offline StateValue prototype](experiments/statevalue_policy/README.md)
- [Offline policy comparison](experiments/offline_policy_comparison/README.md)
- [Measured real-GPU policy comparison](experiments/live_policy_pilot/README.md)
- [Real-GPU comparison with CPU offload](experiments/live_policy_offload/README.md)
- [Five-minute speaker notes](presentation/Speaker_Notes_5min.md)

Raw inputs, logs and runs are not backed up by Git. Keep `.venv`, model caches,
and important run directories in shared home. FreeInference-derived workloads
use anonymized synthetic inputs, not original coding-agent prompt semantics;
the reports record scaling, selection and dataset attribution.
