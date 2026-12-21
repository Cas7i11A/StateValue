# StateValue: value-based KV retention across agent tool gaps

While an LLM agent waits on a tool, its session's KV prefix sits idle in GPU memory that other
sessions need. vLLM evicts idle blocks in LRU order, without knowing when the agent will return or
what a miss costs. StateValue reorders vLLM's eviction so that the idle prefixes saving the most
expected recovery time per byte stay on the GPU.

Course project, COMS 6998 AI-Native Computing (Columbia, Fall 2026), Baichuan Xiang.
Project page: [`website/index.html`](website/index.html).

## Abstract

This artifact contains StateValue's eviction hook for vLLM 0.30 (with an optional LMCache 0.5.5 CPU
tier), its return models, an exact block-level replay of vLLM's prefix cache, the live and offline
experiment drivers, and the machine-readable reports behind every number in the paper. It runs
live replays of FreeInference agent sessions on one GPU and block replays on CPU. The central
result is the whole-chain live test on held-out days: without a CPU tier, StateValue lowers mean
time to first token (TTFT) after tool calls by 8.9% against LRU and is faster in all 12 paired
replays (paper: the live-test table and panels (a) and (b) of the evaluation figure). Every other
table and figure can be regenerated from the committed reports.

## Artifact checklist

| Item | Details |
|---|---|
| Code | <https://github.com/Cas7i11A/StateValue> (this repository) |
| Hardware | One NVIDIA RTX A6000 (48 GB) per live job, 4 CPU cores, 24 GB RAM; block replays on CPU nodes. We used Columbia's Insomnia cluster (Slurm). |
| Software | RHEL 9.3, CUDA 12.9, Python 3.12.16, PyTorch 2.13.0+cu129, vLLM 0.30.0+cu129, FlashInfer 0.6.18.post1, LMCache 0.5.5 (built from tag v0.5.5); Matplotlib for figures |
| Data and models | FreeInference agentic trace, release 2026-08-30_2026-09-05 (Hugging Face `harvardMadsys/freeinference_agentic_trace`, CC-BY-4.0, about 85 MB); Qwen2.5-1.5B-Instruct at revision `989aa79` (3.1 GB, fetched and checksummed by `environment/fetch_model.py`); Qwen2.5-14B-Instruct only for the cost profile |
| Metrics | Mean TTFT after tool calls (returns) vs LRU, with session-level 95% bootstrap intervals; paired replays faster than LRU; GPU misses, CPU restores and recomputed tokens; policy decision time; estimated TTFT in the block replay |
| Time to set up | About 15 min on a GPU node (vLLM install about 3 min, LMCache build about 5 min, model and trace downloads) |
| Time to run | Smoke test: about 3 s on CPU, under 2 min with the GPU check. Central result: two GPU jobs of 1.1 and 1.4 h (about 1.5 h in parallel), or seconds to regenerate it from the committed reports |

## Installation

The environment is pinned in `environment/requirements-cu129.txt`, with the full lock file in
`environment/requirements-cu129-working.txt`. On a GPU node with CUDA 12.9 and
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Cas7i11A/StateValue.git && cd StateValue
bash setup.sh                       # .venv with Python 3.12.16, vLLM 0.30, PyTorch 2.13 (cu129)
bash setup.sh --lmcache             # build LMCache 0.5.5 from its pinned commit into .venv
source environment/activate-cu129.sh
hf download harvardMadsys/freeinference_agentic_trace --repo-type dataset \
  --include "release/2026-08-30_2026-09-05/*" --local-dir freeinference_trace
```

`setup.sh` ends by running `environment/verify_cu129.py` and records the installed packages under
`logs/`. The live job scripts fetch the pinned model to node-local storage themselves
(`environment/fetch_model.py` checks its size and SHA-256). The unit tests, the block replay and
the analysis scripts need no GPU and run in the same `.venv` (they need Python 3.10+ and
`zstandard`); `central_result.py` and `make_manifest.py` need only the Python 3.9+ standard
library, and the figure scripts need Matplotlib.

## Experiment workflow

**Smoke test.** One command checks the installation and the analysis pipeline:

```bash
bash scripts/smoke_test.sh
```

On a GPU node it first checks the CUDA runtime (package versions, an FP16 matmul, the vLLM and
LMCache extension imports). It then runs the 102 CPU unit tests, regenerates the central result
from the committed reports and compares it with the paper, and checks that `manifest.json` matches
the files. The output ends with:

```text
Ran 102 tests in 0.8s

OK
...
CHECK OK: matches the paper
manifest.json is up to date
SMOKE TEST PASSED
```

It takes about 3 s without a GPU and about 1.5 min on an A6000 node, most of it importing vLLM and
LMCache.

**Central result: the live whole-chain test** (paper: live-test table; evaluation figure, panels a
and b). Each job replays the three held-out cohorts of one day under LRU, the horizon forecast and
StateValue, with a warm-up round and two counterbalanced measured rounds, and writes a report to
`experiments/live_policy_chains/RUN_NAME/`. From the repository root, on Slurm:

```bash
sbatch -J repro-sep04 --time=02:00:00 \
  --export=ALL,DAY=2026-09-04,CPU_CACHE=none,RUN_NAME=repro_sep04_tier_off experiments/live_policy_chains/job.sh
sbatch -J repro-sep05 --time=02:30:00 \
  --export=ALL,DAY=2026-09-05,CPU_CACHE=none,RUN_NAME=repro_sep05_tier_off experiments/live_policy_chains/job.sh
# after both finish:
python experiments/live_policy_chains/central_result.py \
  --tier-off experiments/live_policy_chains/repro_sep04_tier_off experiments/live_policy_chains/repro_sep05_tier_off
```

The job script's Slurm header (`--account`, `--partition`, `--gres`) names our cluster; adjust it
for yours. Without Slurm, run `experiments/live_policy_chains/run.sh` with `DAY`, `CPU_CACHE`,
`RUN_NAME`, `HF_HOME`, `PLOT_PYTHON` and `OUT_DIR` set (see its header). The tier-on rows of the
table need `CPU_CACHE=lmcache` (two more jobs, 1.2 and 1.6 h), read with `--tier-on DIR DIR`.

Scripts that regenerate the result from the machine-readable reports:

| Output | Command | Reads |
|---|---|---|
| Live-test table | `python experiments/live_policy_chains/central_result.py` | `experiments/live_policy_chains/sep0{4,5}_tier_{off,on}/` (`requests.csv`, `paired.csv`, `results.json`) |
| Evaluation figure (a–c) | `python figures/make_eval.py` | the same reports, and `experiments/policy_iteration/results/screen-chain-dev-*.json` |
| "Predicted" row | `python -m experiments.policy_iteration.screen OUT.json test_std --chains` | cohorts built from the trace (below) |

**The prediction, on CPU.** The block replay reproduces every live allocation and GPU hit, so the
"Predicted" row and the live miss counts can be checked without a GPU. Building the cohorts takes
about 7 min on three cores and the replay 16 s; the output matches the committed
`experiments/policy_iteration/results/screen-chain-test_std.json` row for row:

```bash
export STATEVALUE_SIM_DIR=runs/repro; t=freeinference_trace/release/2026-08-30_2026-09-05/traces
python -m experiments.policy_iteration.make_cohorts --full-chains runs/repro 2026-09-04 2026-09-05
python -m experiments.policy_iteration.dump_sequences runs/repro/seq-2026-08-30.json $t/2026-08-30.jsonl.zst
python -m experiments.policy_iteration.screen runs/repro/test_std.json test_std --chains \
  --only lru,statevalue,live_statevalue_seq,belady
```

## Evaluation and expected results

Without the CPU tier, the committed reports give (`central_result.py`):

| Mean TTFT after tool calls | Sep 4 | Sep 5 | Both days | 95% interval | Faster | Predicted |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 64.8 ms | 48.0 ms | 55.0 ms | | | |
| Horizon forecast | −2.3% | −2.5% | −2.4% | [−6.8, +1.2] | 10/12 | −3.7% |
| StateValue | −10.1% | −7.8% | −8.9% | [−12.9, −5.6] | 12/12 | −12.3% |

StateValue cuts the returns that recompute their whole prefix from 28.2% to 21.4% and raises full
GPU hits from 60.2% to 65.0%. With the 4 GiB tier, GPU misses are 918 / 856 (LRU), 822 / 740
(horizon forecast) and 752 / 734 (StateValue) on Sep 4 / Sep 5.

**What a rerun should show, and how much it varies.** Placement is deterministic: the cohorts,
arrival order and scores are fixed, so a rerun on the same software makes the same eviction
decisions. Its miss counts and recovery-path shares should match the table exactly, and
`python -m experiments.policy_iteration.validate_sim RUN_DIR` checks every allocation and GPU hit
of a raw run (the job archives it under `runs/live-policy/`) against the block replay. TTFT is wall time on the GPU and varies with the node:
across our 12 paired replays StateValue's change ranged from −5.6% to −13.1%. A rerun should show
StateValue faster than LRU in (almost) every paired replay, a pooled change inside or near
[−12.9, −5.6]%, and the horizon forecast within a few percent of LRU. Live gains were 73% of the
block replay's prediction on both days. With the tier, compare misses rather than TTFT: an LMCache
lookup stall of variable length (median 54 engine steps, about 18 ms) confounds latency.

## Experiment manifest

[`manifest.json`](manifest.json) records, for every reported result: the seeds (cohort seeds 42,
43, 44; engine seed 42; bootstrap seed 0 with 5,000 draws; greedy decoding of 32 tokens), the
configuration of each live run (policies, GPU KV budget and blocks, CPU tier, rounds, arm order,
clock), the model name, revision and dtype, the GPU and PyTorch version recorded by the runner,
the SHA-256 of every input (trace days, cohort plan, fitted return model, cost profile) and of
every report and replay output, the pinned tool versions, the machines, and the resource budgets
(about 48 GPU-hours in total, 5.3 of them for the whole-chain test). It is generated from the
reports by `python scripts/make_manifest.py`; `--check` fails if it is out of date. Each
`results.json` also stores the SHA-256 of the source files that produced it.

## Where each result comes from

| Paper result | Directory | Regenerate from committed data |
|---|---|---|
| Return timing (Background figure, a) | [`wait_gap_profile`](experiments/wait_gap_profile/README.md) | `python figures/make_figures.py` |
| Recovery costs, 1.5B and 14B (Background figure, b) | [`recovery_cost_profile`](experiments/recovery_cost_profile/README.md), [`_larger`](experiments/recovery_cost_profile_larger/README.md) | `python figures/make_figures.py` |
| Cost-gap table; known returns with and without the tier | [`live_policy_oracle`](experiments/live_policy_oracle/README.md), [`live_policy_recompute`](experiments/live_policy_recompute/README.md) | reports in each directory |
| TTL and mean-duration baselines | [`live_policy_adaptive_ttl`](experiments/live_policy_adaptive_ttl/README.md) | `summarize.py` there |
| Live-test table, evaluation figure (a, b) | [`live_policy_chains`](experiments/live_policy_chains/README.md) | `central_result.py`, `figures/make_eval.py` |
| Block-replay baselines, ablations, calibration days, KV budget, 14B, τ | [`policy_iteration`](experiments/policy_iteration/README.md) | outputs in `experiments/policy_iteration/results/` |
| Size ablation (value per byte) | [`live_policy_size_ablation`](experiments/live_policy_size_ablation/README.md) | reports in the directory |
| Method overview figure | — | `python figures/make_overview.py` |

## Method and names

An idle prefix i gets the score p_i · ΔC_i / M_i, and the lowest-scoring idle blocks are evicted
first (no pinning; active blocks are never touched). ΔC is the measured recovery cost of the
fallback path minus GPU reuse (at 4,096 tokens on Qwen2.5-1.5B: reuse 23 ms, CPU restore 37 ms,
recompute 164 ms), M is the prefix's KV bytes, and p = E[exp(−R/τ)] with τ = 2 s, from a sequence
model fitted on one calibration day (Aug 30). The model uses the tool type, whether the last
response called a tool at all, and the session's previous inter-request gap. The hook is in
`statevalue/cache/live_priority.py`.

| Name in the paper | Name in code |
|---|---|
| StateValue | `statevalue_seq` (live), `live_statevalue_seq` (block replay) |
| Horizon forecast | `statevalue`: the same score with P(return within 10 s) from the tool category and time waited |
| Known returns | `statevalue_oracle_no_end` (true 10 s labels) |
| Next-request oracle | `belady` (block replay only) |
| Pace rule, LRU-2, LFU, tool-less first | `pace_rule`, `lru2`, `lfu`, `recency_notool` |

## Repository layout

```text
statevalue/            Python package
  policies/            return models (sequence model, horizon forecast) and TTL/mean-duration baselines
  cache/               vLLM eviction hook, LMCache CPU tier, retain/offload/discard actions
  simulation/          exact block-level replay of vLLM's prefix cache, with the live scorers
  workloads/           FreeInference trace reading and replay cohorts
  demos/               live runners (interleaved policy replay, recovery and action trials)
  profiling/           wait-gap analysis, recovery-cost and live-replay reports
  baselines/           frozen token-ID probe plan and native-LRU serving runner
scripts/               entry points, smoke test, manifest generator
experiments/           one directory per experiment: README, job scripts, reports
figures/               paper and project-page figures (make_figures.py, make_eval.py, make_overview.py)
website/               project page and poster PDF
tests/                 CPU-only unit tests
environment/           CUDA 12.9 requirements and lock file, activation, model fetch and checks
data/freeinference/    one-day trace sample used by the wait-gap analysis
runs/                  local raw runs (ignored), except the fitted return model and the probe plan
manifest.json          seeds, configurations, models, versions, input and output hashes, budgets
```

`statevalue.sh` serves vLLM with LMCache over HTTP for the profiling experiments.

## Data attribution

The FreeInference agentic trace is by Nixon et al. (2026), "From Requests to Sessions: A
Large-Scale Characterization of Human-Driven Agentic Workloads", doi:10.5281/zenodo.23903440,
licensed CC-BY-4.0. Only a one-day sample is included here; the release used for the evaluation is
downloaded as above.
