# Interleaved real-GPU policy comparison

Paired comparisons use statevalue as the reference under sustained idle cache pressure with a common CPU tier.

Policies: statevalue, statevalue_no_size. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 workloads (2 paired replays per workload) of 16 independent synthetic sessions with three requests each. 576 measured requests (384 returning), plus 96 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| mixed | statevalue | 80.64 | 131.51 | 34.7 | 65.3 |
| mixed | statevalue_no_size | 83.86 | 147.86 | 35.0 | 65.0 |

Positive paired savings favor the named policy over statevalue. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Uniform prefixes, when selected, are 4096 tokens. Mixed prefixes are balanced 512/1024/2048/4096 tokens. All sessions are primed before returns. Synthetic lognormal gaps (*Search median 2 s, *Wait/Poll median 20 s, log-space sigma 1) are shared across policies and length mixes at each seed. Synthetic event timestamps set the policy clock. Requests start and finish at the same logical timestamp; CUDA inference is timed in real time. All primes occur at logical time zero. The evaluated workloads are synthetic.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/size-ablation-01`.

## Size normalization ablation

The two arms use the same return probability, profiled recovery cost,
allocator, replay schedule, and cache budgets. The ablation removes only
division by prefix size from the priority score. Each seed has one pair
in each order after common warmup.

| Metric | Original StateValue | Without size normalization |
|---|---:|---:|
| Mean return TTFT | 80.64 ms | 83.86 ms |
| p95 return TTFT | 131.51 ms | 147.86 ms |
| Returning prefix tokens reused on GPU | 34.75% | 34.98% |
| Returns needing CPU restoration | 108 / 192 | 162 / 192 |
| GPU token reuse, 512-token prefixes | 75.00% | 4.17% |
| GPU token reuse, 4096-token prefixes | 25.16% | 54.57% |

Removing the divisor changes the token split for 98 of 192 matched returns.
The original arm reproduces all 192 token splits from the previous
counterbalanced run, and each arm reproduces its placement across both
orders in this ablation. GPU reuse shifts toward the largest prefixes.
Overall restored tokens decrease slightly, from 240,544 to 239,680, while
the number of returns involving a CPU restore rises by 50%. This makes
the distinction between token-weighted reuse and request-level restore
frequency consequential when evaluating this workload.

The variant has higher mean TTFT in four of six pairs. Its pooled mean
is 4.0% higher, with faster 4096-token returns (87.49 to 74.29 ms) and
slower 512- and 2048-token returns. The outcome supports keeping size
normalization as the default for this workload. The greater restore
frequency is consistent with the slower aggregate result, but the
experiment does not isolate per-restore overhead as its cause.

See `size_effect_by_length.pdf` and `size_effect_by_length.csv` for the
length breakdown, `paired.csv` for the six pairs, and
`size_validation.json` for placement checks.
