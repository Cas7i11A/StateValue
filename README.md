# StateValue: value-based KV retention across agent tool gaps

While an LLM agent waits on a tool, its session's KV prefix sits idle in GPU
memory that other sessions need. vLLM evicts idle blocks in LRU order, without
knowing when the agent will return or what a miss costs. StateValue reorders
vLLM's eviction so that the idle prefixes saving the most expected recovery
time per byte stay on the GPU.

Course project, COMS 6998 AI-Native Computing (Columbia, Fall 2026).
Project page: [`website/index.html`](website/index.html).

## Method

An idle prefix i gets the score p_i · ΔC_i / M_i and the lowest-scoring idle
blocks are evicted first (no pinning; active blocks are never touched).

- **ΔC**: measured recovery cost of the fallback path minus GPU reuse. At 4,096
  tokens on Qwen2.5-1.5B, reuse takes 23 ms, a CPU restore from LMCache 37 ms
  and recomputation 164 ms.
- **M**: the prefix's KV bytes.
- **p**: how soon the session returns. The first version uses the tool category
  and the time already waited. The final version (`statevalue_seq`) uses a
  sequence model fitted on one calibration day of FreeInference agent traces.
  It adds whether the last response called a tool and the session's previous
  inter-request gap, and scores E[exp(−R/τ)] with τ = 2 s.

The score is an eviction-order hook in vLLM 0.30
(`statevalue/cache/live_priority.py`), with an optional LMCache 0.5.5 CPU tier.

## Main results

Qwen2.5-1.5B FP16 on one RTX A6000, 256 MiB GPU KV. The replays use held-out
FreeInference sessions; the calibration day is Aug 30.

**Live replay of complete tool chains, no CPU tier.** Sep 4 and Sep 5, three
cohorts each, two counterbalanced rounds, 4,462 returns per arm
([details](experiments/live_policy_chains/README.md)):

| Policy | Mean TTFT after a tool call | vs LRU | Paired rounds faster |
|---|---:|---:|---:|
| LRU (vLLM) | 55.0 ms | | |
| StateValue, first version | 53.7 ms | −2.4% | 10/12 |
| StateValue, sequence model | 50.1 ms | **−8.9%** | 12/12 |

**Offline block replay.** The block replay reproduces every live allocation and
GPU hit ([details](experiments/policy_iteration/README.md)). Without a CPU
tier, Belady's bound is about −20%. A parameter-free rule using the same two
signals gets about 80% of the sequence model's gain. Refitting the model on
any of four calibration days changes the gain by under one point. With the
measured Qwen2.5-14B costs, the projected gain is −13.7% (about 49 ms per
return).

**The cost gap bounds the gain.** With a CPU copy a miss costs about 10 ms,
so the estimated gain falls to about 2%. Live tier-on TTFT is confounded by a
variable LMCache lookup stall, so for tier-on runs only miss counts are
reported as policy effects.

**First version.** These replays stopped each session after three requests.
StateValue tied LRU, while known return times saved 8.5% without the tier.
Fixed and per-tool TTLs never turned an LRU miss into a hit. The three-request
cut made a third of requests a session's last; the whole-chain replay removes
that artifact.

## Experiments

| Directory | Question |
|---|---|
| [`wait_gap_profile`](experiments/wait_gap_profile/README.md) | How long do agents wait between requests? |
| [`recovery_cost_profile`](experiments/recovery_cost_profile/README.md), [`_larger`](experiments/recovery_cost_profile_larger/README.md) | What do GPU reuse, CPU restore and recompute cost (1.5B, 14B)? |
| [`live_policy_size_ablation`](experiments/live_policy_size_ablation/README.md) | Does dividing by prefix size matter? |
| [`live_policy_oracle`](experiments/live_policy_oracle/README.md) | How much would perfect return labels gain, with the CPU tier? |
| [`live_policy_recompute`](experiments/live_policy_recompute/README.md) | Does that gain scale with the miss penalty (tier off)? |
| [`live_policy_adaptive_ttl`](experiments/live_policy_adaptive_ttl/README.md) | Fixed and per-tool TTL, Mean-duration vs StateValue |
| [`policy_iteration`](experiments/policy_iteration/README.md) | Exact block replay; screening, baselines, capacity, 14B projection |
| [`live_policy_chains`](experiments/live_policy_chains/README.md) | Final live test on complete tool chains |

## Layout

```text
statevalue/            Python package
  policies/            return models (first version, sequence model) and TTL/mean-duration baselines
  cache/               vLLM eviction hook, LMCache CPU tier, retain/offload/discard actions
  simulation/          exact block-level replay of vLLM's prefix cache, with the live scorers
  workloads/           FreeInference trace reading and replay cohorts
  demos/               live runners (interleaved policy replay, recovery and action trials)
  profiling/           wait-gap analysis, recovery-cost and live-replay reports
  baselines/           frozen token-ID probe plan and native-LRU serving runner
scripts/               command-line entry points
experiments/           one directory per experiment: README, job scripts, reports
figures/               poster and project-page figures (make_figures.py)
website/               project page and poster PDF
tests/                 CPU-only unit tests
environment/           CUDA 12.9 requirements, activation, model fetch and checks
data/freeinference/    one-day trace sample used by the wait-gap analysis
runs/                  local raw runs (ignored), except the fitted return model and probe plan
```

## Setup

The runs used Columbia's Insomnia cluster (Slurm, RTX A6000, CUDA 12.9).

```bash
bash setup.sh                 # create .venv with vLLM 0.30 (needs uv and a GPU node)
bash setup.sh --lmcache       # build LMCache 0.5.5 into it
source environment/activate-cu129.sh
python -m unittest discover -s tests
```

Held-out traces come from the FreeInference agentic trace (Nixon et al., 2026,
CC-BY-4.0):

```bash
hf download harvardMadsys/freeinference_agentic_trace --repo-type dataset \
  --include "release/2026-08-30_2026-09-05/*" --local-dir freeinference_trace
```

Each experiment README gives its command. Live runs are Slurm jobs
(`sbatch experiments/<name>/job.sh`) that start their own vLLM engine and
LMCache server and archive raw output under `runs/`. Offline screens run on
CPU (`sbatch experiments/policy_iteration/extra_job.sh`). To regenerate the
figures, run `python figures/make_figures.py` (needs Matplotlib).
`statevalue.sh` serves vLLM with LMCache over HTTP for the profiling
experiments.
