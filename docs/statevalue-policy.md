# StateValue policy core

`statevalue/policies/statevalue.py` implements offline probability profiling and a pressure-
triggered decision planner. It also exposes a bridge to the existing isolated
single-prefix executor. It does **not** replace vLLM's native block eviction
inside a concurrent serving workload.

## Prediction target and observable features

The target is the observed gap from the preceding LLM response end to the next
same-chain LLM request start. This measures a potential prefix-reuse opportunity.
The serving adapter must still verify that the prefix is actually compatible.
For a tool batch, use **one next-request gap**. Do not treat individual reported
tool latencies as independent durations or predict the earliest tool completion.
The current traces do not establish a detailed parallel dependency graph.

At a fixed horizon H (default 10 seconds), profile:

`P(t < T <= t + H | T > t, tool type, previous-template-gap bucket)`.

Features available before the current outcome:

- Tool category; a batch uses the sorted multiset of its categories.
- Elapsed wait, rounded down to a precomputed landmark. The forecast refers to
  that landmark, so there is an explicit discretization approximation.
- For a single call, the **previous completed single-call request gap** for
  the same anonymized command template in the same session. Buckets are <=1s,
  <=10s, <=60s, >60s. Read history before adding the current outcome.

The logs expose anonymized arguments, not exact original commands. Hashing those
arguments preserves their redaction but cannot undo template collisions. The
reported tool latency matches the request gap in this local sample, including
batches. Consequently, history is explicitly a **gap proxy**, not a measurement
of an individual command's execution time. Batch gaps never update per-command
history. A previous gap may cross a turn boundary in the same source session;
the current label itself must pass the existing adjacent tool-chain checks.

Lookup falls back from supported tool+history cells to tool-wide cells, then
pooled elapsed cells, then a training-wide constant. Missing history immediately
uses the tool-wide estimate. Default support requires 20 at-risk gaps from
3 source sessions; cells use Beta(1,1) smoothing. These defaults are exploratory,
not selected by a deployment study. Beyond the final landmark or with no support,
the constant fallback is marked unsupported, rather than inferring zero return
probability. Only completed observed returns enter fitting; censored/non-returning
states are not modeled.

## Three-action decisions under pressure

Call `decide` with idle-state metadata and the bytes needed for an incoming
allocation. Without pressure, retain every state. For each evictable state:

1. Look up p and recovery TTFTs at its prefix length.
2. A confirmed resident CPU copy permits `offload`; `discard` is always a
   fallback. Choose the fallback with the lower `p * recovery_ms + control_ms`.
3. Compute GPU retention value relative to that fallback:

   `score = (fallback_expected_cost - p * gpu_reuse_ms) / exclusive_gpu_MiB`.

4. Release the lowest-score states until enough exclusive bytes are reclaimed.
   Other states receive `retain`. Protected/active/shared states are never victims.
   Fail before execution if available idle bytes cannot satisfy the request.

Thus GPU reuse being fastest does not imply retaining everything: memory pressure
determines how much to release, and the score determines which states to release.
With a useful CPU copy, savings are measured against CPU restoration rather than
full recomputation. The planner is a greedy density heuristic, not an optimal
knapsack solver; varying sizes can cause excess eviction.

`gpu_bytes` must be exclusive **reclaimable** bytes. Do not count shared blocks
twice. `cpu_copy=true` means complete storage already confirmed and still present
in the CPU tier; its capacity is already accounted for by the caller/LMCache.
The planner does not allocate CPU space, trigger a fresh CPU write, or evict CPU
copies independently. A true new offload needs a write-cost profile and CPU-budget
admission. Zero control-cost defaults are optimistic; measured recovery TTFT
excludes initial storage, cache-control calls and quiescence checks.

Recovery costs interpolate medians only within the measured 512–4096-token
range. They come from the existing Qwen2.5-1.5B FP16 **RTX A6000** profile. Do not
interpret them as calibrated costs for a different GPU, model, dtype, or serving
configuration. Profile the target system before a live comparison.

## Reproduce the offline prototype

Run from the project directory; these commands do not start GPU services:

```bash
.venv/bin/python scripts/statevalue_policy.py fit \
  data/freeinference/2026-05-17.jsonl.zst \
  --output experiments/statevalue_policy/return_model.json --evaluate

.venv/bin/python scripts/statevalue_policy.py plan \
  --model experiments/statevalue_policy/return_model.json \
  --costs experiments/recovery_cost_profile/results.json \
  --states experiments/statevalue_policy/example_states.json \
  --bytes-to-free 234881024 \
  --output experiments/statevalue_policy/example_plan.json
```

The example state metadata is **constructed**, not a replay of live concurrent
requests. It produces offload for a state with a CPU copy, discard for a lower-
value state without one, and retain for a short high-value state. The plan logs
probability source, risk support, fallback, recovery costs, score and input hashes.

Inside a runner that already owns both services and has primed **one isolated
prefix**, `execute_isolated(plan, states, controller)` passes its chosen action to
`CacheActions.apply`. This bridge requires confirmed CPU storage, even for discard,
because the existing demo's acceptance checks require it. Multi-state plans are
rejected before mutation. Retain still does not pin; offload uses an existing CPU
copy; discard/reset is global. This bridge was tested with a mocked controller;
no new GPU execution is claimed here.

## Preliminary forecast diagnostic

The existing 25-session trace yields 1,224 eligible gaps; 528 have an observed
previous-template gap. Leave-one-source-session-out fitting never uses labels
from the held-out session. Its earlier completed invocation history remains
available as a causal test-time feature. All methods use the same 3,885 eligible
landmark examples, at elapsed times 0, 1, 5, 10, 30 seconds; scores give equal
weight to each tested source session.

| Forecast | Session-average Brier, lower is better |
|---|---:|
| Constant training probability | 0.23518 |
| Pooled elapsed time | 0.23602 |
| Tool type + elapsed | 0.21886 |
| Tool type + elapsed + prior-template gap | 0.20346 |

The new history forecast used a supported history cell for 893 examples, a
tool-wide fallback for 2,321, and pooled fallback for 671. Missing history does
not become a separate predictive feature.

These are exploratory retrospective results on the same small local trace file.
They are not chronological/user-held-out evaluation, confidence intervals, or a
demonstration of policy superiority. Correlated observations, anonymization,
selection of completed returns, and the fixed horizon limit interpretation.
The model saved for planning uses all sessions **after** this held-out diagnostic;
it must not be used to claim held-out performance on those same sessions.

## Remaining work

- Integrate selective, shared-block-safe eviction and reliable CPU residency
  metadata with the serving scheduler; use measured active GPU pressure.
- Measure CPU-write and decision/control overhead on the target GPU.
- Freeze a separate evaluation split/workload, then compare native LRU, fixed
  TTL, mean-duration cost-aware, and StateValue at matched budgets.
- Evaluate latency/goodput under contention and ablate tool type, history,
  horizon and recovery-cost estimates. A predictor improvement alone is not
  a cache-policy result.

## Offline policy comparison

The simulator is implemented under `statevalue/simulation/`, with entry point
`scripts/compare_policies.py`. It compares simulated **prefix LRU** with StateValue;
it does not emulate native vLLM block sharing. Each eligible trace segment gets
an independent, fixed 512/1024/2048/4096-token prefix. Sizes are assigned by a
fixed hash seed, rather than copied from original model token lengths.

Five source-session folds keep each evaluation session out of its predictor's
training data. Session starts are aligned into a controlled ten-second overlap
window with three layout seeds; all within-session observed timestamps remain
unchanged. The simulator processes request starts and completions, protects
active prefixes and enforces GPU and CPU capacity. Completion precedes arrival
at equal timestamps. Nonpositive-duration segments are excluded and counted.
GPU budgets start at the largest active footprint across folds/layouts, avoiding
impossible active allocations; the final budget can retain every context.

There are two separately labelled experiments:

- **Write-through CPU tier:** identical CPU admission and CPU LRU for both
  policies. The outcome is estimated recovery cost per returning request,
  excluding unavoidable first accesses and initial CPU-write costs. GPU victim
  order is the policy difference under the default zero control overhead.
- **Fresh offload:** LRU spills a victim if CPU capacity permits; StateValue
  compares discard with the expected benefit of storing/restoring a CPU copy,
  including assumed write cost and estimated harm from CPU-LRU replacement.
  The outcome includes all requests and charged writes/controls. Write rates
  0, 0.1, 1 ms/MiB are sensitivity assumptions, not profiled transfer costs.

Both start cold. CPU capacity is enforced even when a GPU copy exists. CPU reads
and writes update CPU LRU; GPU use lasts through request completion. A restored
prefix's CPU read is treated as instantaneous before GPU admission. No transfer
bandwidth/concurrency is simulated. Terminal contexts remain cached until a
policy removes them; the simulator does not reveal future non-return labels.
Only current metadata is passed to the victim selector. Reported costs do not
move the fixed event timeline, so there is no queueing/goodput prediction.

Run from the project root, using unused raw and report directories:

```bash
.venv/bin/python scripts/compare_policies.py \
  data/freeinference/2026-05-17.jsonl.zst \
  --output runs/offline-policy/my-comparison \
  --report experiments/my-offline-comparison --no-plots

# A plotting Python environment with matplotlib can render without rerunning:
python3 -m statevalue.simulation.report experiments/my-offline-comparison
```

Omit `--no-plots` when matplotlib is available in the simulation environment.
Optional flags set GPU/CPU budgets, assumed write/control costs, split and layout
seeds. `--policies lru statevalue statevalue_no_history` adds a history ablation.
Explicit GPU budgets below the protected active footprint are rejected before
creating output. Existing output/report directories are never overwritten.

Raw output preserves the frozen workload, per-fold predictor models and split
identities, per-run metrics, a complete code snapshot, input/code hashes, and
request/action audits at the tightest capacity for the first arrival layout and
smallest positive CPU budget. Compact results include paired comparisons, path
rates, eviction counts, and PNG/PDF/SVG figures. Negative comparisons remain in
the output. Layout ranges are sensitivity ranges, not confidence intervals.

The completed [offline comparison](../experiments/offline_policy_comparison/README.md)
is an exploratory boundary case: LRU already gets almost every return on GPU,
and StateValue does not improve recovery cost in this workload. Fresh-offload
savings depend on the assumed write cost and are reported separately.

## Minimal real-GPU policy comparison

`statevalue/cache/live_priority.py` wraps only the owned engine's allocator and
request-completion hooks. Baseline allocation preserves vLLM's original free-list
order. StateValue stably reorders zero-reference blocks by their registered
prefix's predicted recovery savings per byte, leaving all active blocks out of
the candidate queue. Unregistered generated suffix blocks have neutral value.
No installed vLLM package files are modified. This path is restricted to one
full-attention KV group, independent 16-token-aligned prefixes, and serial
requests in an in-process vLLM engine.

The CPU budget is **zero** for both policies, so the experiment isolates retain
versus discard and recomputation. It does not measure offload/CPU restoration.
Three requests prime A/B/C, then A or B returns with a new 16-token suffix.
4096-token prefixes force eviction in the 256 MiB pool; 2048-token prefixes form
a no-pressure control. A has synthetic fast-tool metadata and B/C slow-tool
metadata; the reverse-return case measures the cost when the low-score prefix
returns instead. The score uses the saved H=10s table and recovery-cost profile.
Those labels are controlled inputs, not newly executed tools or a held-out trace.

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python scripts/live_policy_pilot.py --output runs/live-policy/my-pilot \
  --repeats 10 --warmups 2

# Summarize with a Python that has matplotlib; the serving environment is unchanged.
python3 -m statevalue.profiling.live_policy --run runs/live-policy/my-pilot \
  --output experiments/my-live-policy-pilot
```

The runner excludes model startup and warmups, cold-resets prefix caching per
trial, alternates policy order, verifies exact output counts and cached-token
accounting, and records actual allocated/evicted block IDs. Metrics include
engine-level TTFT, completion latency, prefill tokens, cached blocks, GPU cache
residency, CUDA memory, policy/common-hook time, and serial workload requests/s.
TTFT starts at engine submission and ends at the first returned token; it is
not the HTTP-to-first-nonempty-text definition used in the old recovery profile.
All displayed latency results are freshly measured; no simulated cost is used
as the outcome. Eager inference and four allocated CPU threads are fixed across
both policies. Output CSVs retain all measured samples, including slow samples.

Completed [real-GPU results](../experiments/live_policy_pilot/README.md) contain
240 measurement requests after 48 excluded warmup requests, with no active
preemptions. Both favorable and unfavorable return patterns must be reported;
this controlled pilot establishes executable policy effects, not general
superiority, task success, or concurrent-serving throughput.

## CPU-enabled live comparison and offload reference

Add `--cpu-cache lmcache` to the live runner to launch an owned 4 GiB CPU LRU
tier and measure three policies at the same GPU/CPU budgets: native LRU + CPU,
StateValue + CPU, and always-offload. The last reference invalidates idle GPU
lookup entries after completed CPU storage; it restores from CPU on return even
when all prefixes could have fit on GPU. CPU and GPU caches start cold per trial.
Policy order cycles through permutations across rounds.

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python scripts/live_policy_pilot.py --cpu-cache lmcache \
  --output runs/live-policy/my-offload-pilot --repeats 10 --warmups 2
python3 -m statevalue.profiling.live_policy --run runs/live-policy/my-offload-pilot \
  --output experiments/my-offload-pilot
```

All three policies use LMCache's existing write-through admission. A CPU-backed
prefix is confirmed only after its full storage completes, the engine settles,
and CPU sessions/locks are idle. StateValue then uses CPU-restore minus GPU-reuse
cost as the retention benefit, with recomputation as the fallback when no CPU
copy is confirmed. It does not charge a new copy at GPU eviction time or implement
demand-triggered CPU admission. The fixed 4 GiB tier exceeds this pilot's complete
working set; arbitrary CPU capacity pressure/residency changes are outside scope.

The connector returns separate GPU and extra CPU hit counts. Each request's CPU
count must match completed `Retrieved ... tokens` server logs, and GPU hits + CPU
restores + computed prefill must equal prompt tokens. CSVs also record CPU store
tokens, server-reported store/restore durations, CPU resident bytes/objects,
post-output drain/poll time, storage-inclusive latency and GPU-invalidation cost.
Server durations are rounded transfer-path times and can overlap inference;
they are not isolated PCIe transfer costs. Drain/storage-inclusive measurements
include the harness's housekeeping and status polling. GPU lookup invalidation
does not deallocate the reserved CUDA KV pool.

See the [CPU-offload experiment](../experiments/live_policy_offload/README.md) for
measured timings, recovery-source breakdowns and raw artifact locations. The
earlier GPU-only experiment remains a separate zero-CPU-budget comparison.

## Interleaved multi-session live experiment

The follow-up runner freezes 16 independent sessions with three requests each,
compares uniform 4096-token prefixes against balanced 512/1024/2048/4096-token
prefixes, and pairs native LRU with StateValue over seeds 42/43/44. Both use the
same 256 MiB GPU KV pool and 4 GiB write-through CPU tier. It measures all returns,
not a selected target prefix. One full uniform replay per policy is excluded as
warmup: 96 warmup requests plus 576 measured requests.

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python scripts/live_policy_interleaved.py --output runs/live-policy/my-interleaved
# Use a Python environment with matplotlib for plotting.
python3 -m statevalue.profiling.live_interleaved \
  --run runs/live-policy/my-interleaved --output experiments/my-interleaved
```

Synthetic lognormal tool gaps determine return order after all 16 initial primes;
they are not slept. The policy sees actual elapsed inference time, tool category,
and prefix length, without future return order or turn count. Tool-category
correlation is deliberately constructed, so results are controlled workload
evidence, not held-out real-trace performance. The runner preserves frozen tokens,
order, source hashes, exact allocator decisions, CPU logs, and per-request timings.
The report validates pairing and accounting, then reports mean/p95 return TTFT,
completion latency, token-weighted GPU/CPU prefix fractions, recomputation, CPU
storage, memory and decision overhead, including each seed separately.

## Fixed TTL and mean duration baselines

Both baselines use the same idle victim interface as StateValue. Free GPU blocks
without cached data are used first. The policies share CPU admission with LRU,
and use native queue order for equal scores in the live engine.

- **Fixed TTL** uses a configurable `--fixed-ttl` window (10 seconds by
  default). The clock starts when the request finishes. On the next request,
  before prefix lookup, the policy clears idle GPU prefix entries whose age
  has reached the window. CPU copies remain available in the live runner.
  Under capacity pressure, the allocator uses native LRU even within the
  window. Expiry is checked at request boundaries.
- **Mean duration** ranks an idle prefix by
  `max(0, fallback recovery cost - GPU reuse cost) / (KV MiB × mean wait seconds)`.
  Offline fresh offload adds the configured write and control costs where they
  apply. The mean is computed over completed gaps for each tool category with at
  least 20 gaps from three sessions. Other categories use the pooled mean. The
  denominator floors the mean at 1 ms. The score uses the total mean wait
  throughout the idle interval. It adapts InferCept's resource cost reasoning to
  the common eviction interface.

Offline comparisons fit means on the same training sessions used by StateValue
in each fold. The live runner takes explicit calibration trace paths and records
the fitted values and input hashes. To select all four policies, pass
`--policies lru fixed_ttl mean_duration statevalue` to either runner.
For live runs also pass `--duration-trace data/freeinference/2026-05-17.jsonl.zst`
or the intended calibration inputs.

For a live comparison with aligned policy timing, pass `--policy-clock logical`.
Each synthetic event timestamp sets the cache age clock. Requests start and
finish at the same logical instant, while TTFT and completion are measured on
the GPU in wall time. The elapsed policy clock therefore excludes serial GPU
service time and harness overhead. Pass `--functional-checks` with the logical
clock and the standard GPU budget to check TTL recovery and mean duration
victims before warmup. `--calibration-trace` fits both waiting models on the
same selected trace inputs, which remain separate from the synthetic workload.

Use `--arm-order counterbalanced --mixes mixed --policies lru statevalue`
to replay both relative orders for each measured seed after a common warmup.
Each pair starts both arms with cold caches. The first order alternates across
seeds. The report keeps each pair separate in `paired.csv`. Request telemetry
records submission time, the wall time through the first engine step after
submission, and the number of engine steps through the first token. An engine
step can poll without issuing GPU work. Its timing and count describe the serving
loop, while LMCache logs report the server transfer path separately.

The live size ablation uses `--policies statevalue statevalue_no_size
--reference-policy statevalue --arm-order counterbalanced --mixes mixed`.
Both arms use the same frozen return model, recovery costs, age clock and
allocator. The second arm ranks by probability times recovery savings and
omits division by the prefix size. The order repeats in both directions
for each seed. Positive savings in the paired CSV favor the ablation.

The live elapsed-time ablation uses `--policies statevalue statevalue_fixed_probability
--reference-policy statevalue --arm-order counterbalanced --mixes mixed`.
The fixed variant looks up each tool category at age zero throughout the wait.
Both arms preserve the same fitted table, recovery savings, and KV size divisor.
The reported CPU restore request count complements the total restored tokens.

To compare on a separate FreeInference release file, pass
`--heldout-trace PATH --calibration-exclude TRAIN_PATH --return-model MODEL
--policy-clock logical --arm-order counterbalanced
--policies lru statevalue statevalue_fixed_probability`.
The runner excludes calibration IDs and creates disjoint cohorts from eligible
three-request tool chains. Each chain reuses its common source block prefix,
mapped to synthetic token IDs with two tokens per source block, rounded down
to 16-token blocks and capped at the recovery profile's maximum length.
It retains the two observed tool-related gaps and changes tool category on
request completion. Session starts are placed within a controlled 10-second
window. The GPU actions are real, while time-based placement uses the frozen
logical timeline.

The live `statevalue_full_prefix` variant keeps StateValue's base score and
adds `p × 10 ms / block MiB` to the first eviction from a fully resident,
idle prefix with a confirmed CPU copy. The 10 ms value is a fixed heuristic
chosen before validation using the partial restore timing sweep. During
multi-block allocation, after one block is selected from that prefix the
remaining blocks return to its base priority. The variant has no GPU pin
and still evicts a complete prefix when capacity requires it.

A held-out replay can include `mean_duration` by passing
`--mean-waits-from PATH/TO/PRIOR/config.json`. The config must contain
the fitted per-tool and pooled means and the hash of the excluded
calibration file. This lets the replay reuse the original mean estimates
alongside the frozen return probability model. Use
`--policies lru fixed_ttl mean_duration statevalue` for the matched
four-policy comparison.
