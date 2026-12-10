# Interleaved real-GPU policy comparison

Question: does the frozen StateValue GPU retention priority improve all returning requests under sustained idle-cache pressure, with a common CPU cache?

Policies: lru, statevalue. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 workloads (2 paired replays per workload) of 16 independent synthetic sessions with three requests each. 576 measured requests (384 returning), plus 96 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| mixed | lru | 87.55 | 155.28 | 34.6 | 65.4 |
| mixed | statevalue | 87.31 | 146.18 | 34.7 | 65.3 |

Positive paired savings favor the named policy over LRU. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Uniform prefixes, when selected, are 4096 tokens. Mixed prefixes are balanced 512/1024/2048/4096 tokens. All sessions are primed before returns. Synthetic lognormal gaps (*Search median 2 s, *Wait/Poll median 20 s, log-space sigma 1) are shared across policies and length mixes at each seed. Synthetic event timestamps set the policy clock. Requests start and finish at the same logical timestamp; CUDA inference is timed in real time. All primes occur at logical time zero. The evaluated workloads are synthetic.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/mixed-counterbalanced-01`.

## Paired repeat and timing findings

The three mixed-length workloads use the same requests, logical time, fitted
probability table, and KV quotas as the earlier four-policy comparison. After
one common warmup replay per policy, each seed runs both relative orders.
Each arm starts with empty GPU and CPU caches.

| Policy | Mean return TTFT (ms) | p95 return TTFT (ms) | GPU prefix tokens (%) |
|---|---:|---:|---:|
| Native LRU | 87.55 | 155.28 | 34.57 |
| StateValue | 87.31 | 146.19 | 34.75 |

StateValue wins four of the six mean TTFT pairs, ranging from an 8.33% slowdown
to a 5.67% speedup, with a pooled mean reduction of 0.25 ms (0.28%). Both policy
orders contain wins and losses. The pooled p95 decreases by 9.10 ms, with
three per-pair p95 improvements and three regressions. These are descriptive
comparisons over the same three workloads. All 384 return requests reproduce
the same GPU, CPU, and computed token split for their policy as the original run.

In the two previous runs, seed 42 StateValue requests with CPU restoration
increased by 25.75 ms in mean TTFT between runs, while their reported LMCache
restore time increased by 0.28 ms and policy decision time by 0.02 ms. The new
telemetry puts request submission plus the first engine step at about 1 ms on
average. Almost all TTFT occurs in later engine steps. Returns using CPU
restoration take more steps before the first token than full GPU hits, but
the step count includes polling and cannot distinguish connector wait from
inference. The server restore log measures the server path and its duration
can overlap other work.

See `prior_timing_deltas.csv` for matched changes between the two earlier
runs, `timing_breakdown.csv` for the new measurements by order and recovery
path, and `paired.csv` for the six pairs.
