# Profiling guide

Recovery costs and waiting gaps measure different inputs to the policy.

## Recovery-cost profiling

Purpose: measure the empirical recovery-cost term needed by future retention
policies. The functional action checks establish which path executes; this
profiling measures how much end-to-end time those paths take as prefix length
changes.

The experiment compares GPU reuse, CPU restoration, and full recomputation at
512, 1024, 2048 and 4096 prefix tokens. It uses the same model revision, enabled
LMCache connector, 256 MiB GPU KV budget and 4 GiB CPU cache for every path.
Each query appends 16 tokens and generates exactly 32 tokens with seed 42.

### Reproduce

On an allocated GPU node, with no other requests or listeners on the service
ports, choose a fresh output directory:

```bash
cd ~/statevalue/StateValue
source environment/activate-cu129.sh
python scripts/action_demo.py --profile --repeats 10 --warmup-repeats 2 \
  --output runs/recovery-profile/my-profile-01
```

All 12 conditions warm up twice before formal measurement. The 10 measurement
rounds cyclically rotate both the length order and the path order. Each trial
first clears both tiers, primes its frozen prefix, confirms CPU storage, and
applies the requested cache action. Every path must pass the same exact token
and cache-evidence checks used by the functional demo. Failures stop the run;
no failed sample is silently discarded or replaced.

There are 24 excluded warmup trials and 120 measured trials, each comprising a
priming request and a reuse request: 288 requests altogether. Cold cache state
does not mean a cold compiler or a restarted server. Warmup and measurement use
one service lifetime, with cache invalidation between trials.

### Analysis

Use a Python environment with matplotlib for plots; inference dependencies are
not changed by reporting. The report refuses incomplete/unaccepted runs and
refuses to overwrite an existing report directory:

```bash
python scripts/recovery_profile_report.py \
  --run runs/recovery-profile/my-profile-01 \
  --output experiments/my-recovery-profile
```

Use `--no-plots` if matplotlib is unavailable. Outputs include `results.json`,
`samples.csv`, a Markdown report, and PNG/PDF/SVG figures. Median and IQR are
descriptive; all measured timings, including slow samples, remain in the CSV
and figure. Paired differences are matched by length and round. Negative
savings are preserved.

### Interpretation

TTFT is measured from immediately before the HTTP request until the first
nonempty streamed text. It includes serving, lookup, restoration and execution
overheads on the selected path. It excludes service startup, priming and its
initial CPU storage, cache-control requests, and quiescence polling.

Consequently, this measures recovery paths rather than pure GPU compute, pure
PCIe transfer, or total proactive offload cost. The recompute path still has the
same enabled LMCache connector, misses both tiers, and may store newly computed
KV; it is not a connector-disabled benchmark.

The measurements can inform a future cost model and expose how savings change
with prefix length. GPU-versus-CPU savings and CPU-versus-recompute savings
are reported separately because the alternative tier changes the value of
retention. They do not evaluate return probabilities, competing
requests, capacity opportunity costs, TTL, or StateValue. Results apply to the
tested model, GPU, synthetic prefix and implementation. See the generated
`experiments/recovery_cost_profile/README.md` for the completed run and results.


## Waiting-gap profiling

This CPU-only analysis complements recovery-cost profiling. It asks whether
observed tool-related request gaps vary enough to motivate return-time modeling,
and whether a simple elapsed-only estimator improves a held-out-session check.

Run on the existing local input, without downloading or expanding the dataset:

```bash
cd ~/statevalue/StateValue
source environment/activate-cu129.sh
python scripts/wait_gap_profile.py data/freeinference/2026-05-17.jsonl.zst \
  --output experiments/my-wait-gap-profile --no-plots
```

The script refuses an existing output directory. Omitting `--no-plots` also
creates the figures if that Python environment has matplotlib installed. The
inference environment does not need new packages; plotting can instead use the
existing system matplotlib with the saved CSV/JSON and `figures()` helper.

Definition: the gap from a completed LLM request to the next tool-triggered
request, with adjacent steps in the same turn and unchanged model/provider.
It uses the replay converter's eligibility rules. Subagents and rejected
transitions are excluded; rejected transitions are never bridged. A batch of
tool calls contributes one observed gap, not independent tool timings. No replay
time scaling is applied.

Defaults are fixed windows H=1 and H=10 seconds, an elapsed-time grid including
0, 1, 5, 10 and 30 seconds, and 1,000 whole-source-session bootstrap draws with
seed 42. Solid conditional curves require at least 30 at-risk gaps and 10 source
sessions. The support cutoffs are descriptive guardrails, not a significance test.

The retrospective prediction diagnostic leaves each complete source session out
of training. It compares a constant training start-window frequency, a training
mean fitted to an exponential assumption, and a training elapsed-conditional
frequency. Training counts are gap-weighted. The primary Brier summary gives
each tested session equal weight; pooled-example scores are also retained.
The mean-exponential forecaster is not the mean-duration cache policy.

Current results: [report](../experiments/wait_gap_profile/README.md),
[findings](../experiments/wait_gap_profile/README.md), and
[machine-readable results](../experiments/wait_gap_profile/results.json).
All risk counts, bootstrap intervals, individual gaps and held-out predictions
are saved. Long gaps and negative prediction results are retained.

The source's `tool_calls.latency_ms` is a gap-to-next-request field, not separate
tool-execution profiling. This analysis includes only observed eligible returns;
terminal tool calls without a next request are counted separately. It does not
estimate an unconditional probability of eventual return, and it does not test
cache-policy benefit. Session mixtures, sparse tails, source selection and
repeated accounts limit generalization.

Source: Nixon et al. (2026), *From Requests to Sessions: A Large-Scale
Characterization of Human-Driven Agentic Workloads*, doi:10.5281/zenodo.23903440.
Dataset: [harvardMadsys/freeinference_agentic_trace](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace),
CC-BY-4.0. Field semantics: [official trace format](https://github.com/HarvardMadSys/freeinference_agentic_trace#trace-format).

The live partial recovery sweep uses the same in-process runtime as the
policy replay. With the pinned model cache and serving environment active:

```bash
python scripts/live_policy_interleaved.py --recovery-sweep \
  --output runs/live-policy/my-recovery-sweep
python3 -m statevalue.profiling.live_recovery \
  --run runs/live-policy/my-recovery-sweep --output experiments/my-recovery-sweep
```

Each cold trial primes a single 4096-token prefix, confirms its CPU storage,
and invalidates a controlled GPU tail before returning with a fixed 16-token
suffix. The report pairs each restored-token amount with the full GPU hit
from the same round. Allocation-to-ready time covers the engine-side receive
path and polling. Scheduled prefill to first token includes model execution,
sampling, and output handling.
