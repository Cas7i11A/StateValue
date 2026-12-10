# Interleaved real-GPU policy comparison

Question: does the frozen StateValue GPU retention priority improve all returning requests under sustained idle-cache pressure, with a common CPU cache?

Policies: lru, fixed_ttl, mean_duration, statevalue. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 6 paired workloads of 16 independent synthetic sessions with three requests each. 1152 measured requests (768 returning), plus 192 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| uniform | lru | 92.88 | 141.83 | 16.2 | 83.8 |
| uniform | fixed_ttl | 92.74 | 152.40 | 13.1 | 86.9 |
| uniform | mean_duration | 91.96 | 145.09 | 11.5 | 88.5 |
| uniform | statevalue | 90.31 | 135.44 | 14.7 | 85.3 |
| mixed | lru | 83.18 | 144.83 | 34.6 | 65.4 |
| mixed | fixed_ttl | 78.53 | 143.74 | 25.0 | 75.0 |
| mixed | mean_duration | 82.93 | 133.51 | 34.7 | 65.3 |
| mixed | statevalue | 76.80 | 131.45 | 34.7 | 65.3 |

Positive paired savings favor the named policy over LRU. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Uniform prefixes are 4096 tokens. Mixed prefixes are balanced 512/1024/2048/4096 tokens. All sessions are primed before returns. Synthetic lognormal gaps (*Search median 2 s, *Wait/Poll median 20 s, log-space sigma 1) are shared across policies and length mixes at each seed. Synthetic event timestamps set the policy clock. Requests start and finish at the same logical timestamp; CUDA inference is timed in real time. All primes occur at logical time zero. The evaluated workloads are synthetic.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/four-logical-02`.

## Findings

- Mixed lengths: StateValue reduces mean return TTFT from 83.18 to 76.80 ms
  (7.7%) and p95 from 144.83 to 131.45 ms (9.2%) versus LRU. Mean changes
  favor StateValue in all three seeds, with reductions of 9.17%, 2.59%, and
  11.02%. Fixed TTL has a lower median than StateValue (70.93 vs 75.78 ms),
  but a higher mean and p95. Mean duration is close to LRU on the mean.
- Uniform prefixes: StateValue has the lowest pooled mean (90.31 vs 92.88 ms
  for LRU), but is slower in two seeds. The 16.32% reduction in the third seed
  outweighs those losses. The uniform result is sensitive to workload seed.
- Mixed GPU reuse is 34.75% for StateValue and 34.57% for LRU. StateValue
  increases 512- and 1024-token GPU reuse while decreasing 4096-token reuse
  (37.29% to 25.16%). With nearly identical total GPU reuse, the TTFT gap
  cannot be attributed to an aggregate GPU hit-rate increase. These paired
  results do not isolate the causes of the latency gap.
- The calibration file under `freeinference_trace` is dated 2026-08-30.
  Its 26,814 eligible gaps from 254 sessions fit both waiting models.
  The evaluated workload uses synthetic event times on a shared logical
  clock, with measured GPU service and no real agent replay. This run
  changes both the clock and calibration data relative to the older pilot.

The separate live checks confirmed TTL expiry and the expected mean duration
eviction. TTL retained all 4,096 tokens on GPU before expiry and restored all
4,096 from CPU after expiry. In the mean duration check, all 186 owned victim
blocks came from the lower-priority context. The higher-priority return reused
4,096 GPU tokens. LMCache stopped after the run and both service ports closed.
