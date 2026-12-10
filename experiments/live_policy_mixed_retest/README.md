# Interleaved real-GPU policy comparison

Question: does the frozen StateValue GPU retention priority improve all returning requests under sustained idle-cache pressure, with a common CPU cache?

Policies: lru, statevalue. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 paired workloads of 16 independent synthetic sessions with three requests each. 288 measured requests (192 returning), plus 96 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| mixed | lru | 89.76 | 149.89 | 34.6 | 65.4 |
| mixed | statevalue | 91.37 | 157.13 | 34.7 | 65.3 |

Positive paired savings favor the named policy over LRU. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Uniform prefixes, when selected, are 4096 tokens. Mixed prefixes are balanced 512/1024/2048/4096 tokens. All sessions are primed before returns. Synthetic lognormal gaps (*Search median 2 s, *Wait/Poll median 20 s, log-space sigma 1) are shared across policies and length mixes at each seed. Synthetic event timestamps set the policy clock. Requests start and finish at the same logical timestamp; CUDA inference is timed in real time. All primes occur at logical time zero. The evaluated workloads are synthetic.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/mixed-retest-01`.

## Reproduction across runs

The original four-policy run placed StateValue before LRU for each mixed
workload seed. This run compares the same two policies with LRU first for all
three seeds. It uses the original fitted return model and exactly the same
request tokens, event times, GPU/CPU budgets, inference model, and policy
controller code.

| Run | LRU mean TTFT (ms) | StateValue mean TTFT (ms) | StateValue change |
|---|---:|---:|---:|
| Original four-policy run, mixed only | 83.18 | 76.80 | 7.67% faster |
| Two-policy retest, mixed only | 89.76 | 91.37 | 1.80% slower |

The original mean difference favors StateValue on all three seeds. In the
retest, StateValue is 13.64% slower on seed 42 and 4.35% and 2.17% faster on
seeds 43 and 44. Retest p95 TTFT is 149.89 ms for LRU and 157.13 ms for
StateValue. The cache outcomes reproduce exactly: 192 of 192 matched
returning requests have identical GPU hit, CPU restore, and computed prefill
token counts across runs for the same policy.

The mean TTFT improvement did not reproduce. The arm order changed along with
the surrounding trial schedule and warmup mix, so this comparison does not
isolate the effect of arm order. The repeatability of placement and the
variation in latency motivate attribution of CPU restore and first-token
service time before drawing performance conclusions.

See `cross_run_pairs.csv` for all six paired means and
`cross_run_validation.json` for the frozen inputs and token checks.
