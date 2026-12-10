# Interleaved real-GPU policy comparison

Question: does the frozen StateValue GPU retention priority improve all returning requests under sustained idle-cache pressure, with a common CPU cache?

Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV budget, 4 GiB LMCache write-through CPU tier. Native block LRU and StateValue share the engine and instrumentation. Six paired workloads: two length mixes × three seeds. Each workload has 16 independent synthetic sessions and three requests per session. 576 measured requests (384 returning), plus 96 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| uniform | lru | 49.43 | 53.64 | 16.2 | 83.8 |
| uniform | statevalue | 51.72 | 57.09 | 11.5 | 88.5 |
| mixed | lru | 40.91 | 53.15 | 34.6 | 65.4 |
| mixed | statevalue | 41.46 | 53.80 | 32.0 | 68.0 |

Positive paired savings favor StateValue; all three seed outcomes are retained in paired.csv. These are workload-seed repetitions, not confidence intervals or independent reruns of each exact workload. Execution order alternates between workload mixes: LRU first for uniform and StateValue first for mixed, consistently across seeds. Warmups precede measurement, but within-mix arm order is not counterbalanced; remaining time/order effects are a limitation.

Uniform prefixes are 4096 tokens. Mixed prefixes are balanced 512/1024/2048/4096 tokens. All sessions are primed before returns. Synthetic lognormal tool gaps determine return ordering (*Search median 2 s, *Wait/Poll median 20 s, log-space sigma 1); they are not slept or replayed as real timing. The scorer uses actual elapsed wall time during serial inference. Both length mixes share tool labels and request order at each seed. This is a controlled prior-correlated workload, not a held-out real trace or a validation of prediction accuracy.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. Both arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures engine submission to first token, excluding external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/mixed-01`.

## Findings and limits

StateValue's mean return TTFT is 4.63% higher for uniform prefixes and 1.35% higher for mixed lengths. Every one of the six paired workload-seed mean differences favors LRU. With only three seeds per mix and fixed within-mix arm order, these are descriptive differences rather than statistical significance claims. Return completion latency is nearly unchanged: 488.69/489.96 ms (LRU/StateValue) for uniform, and 484.29/483.87 ms for mixed.

GPU prefix-token reuse falls from 16.23% to 11.54% for uniform and from 34.57% to 32.01% for mixed. Mixed-length breakdown shows that the density score favors small prefixes: 512-token GPU reuse rises from 33.33% to 62.50%, while 4096-token GPU reuse falls from 37.29% to 22.57%. The corresponding return TTFT changes are 36.19 to 35.57 ms and 48.18 to 50.27 ms. This identifies a placement tradeoff, without proving which scoring assumption caused the loss. The scoring/reordering decision averages about 0.9 ms per request; changing the inference model is not the immediate diagnostic priority.

All returning prefixes are recovered from GPU or CPU; no returning prefix is recomputed. The 16-token new suffix is computed on every return. Thus this evaluates GPU retention against an existing CPU copy, not demand-triggered three-action admission. Next priorities are to validate probability calibration against actual replay elapsed times, reprofile recovery benefits in the same eager serving mode, inspect the prefix-size tradeoff, and counterbalance arm order before claiming policy gains. Synthetic ordering is compressed without preserving its sampled gap durations, so it cannot validate the prediction model on real elapsed tool times.

Warmup covers the uniform 4096-token workload. One measured cold 512-token prime has TTFT 972.67 ms; it is retained in requests.csv and all-request metrics. No measured sample is removed. The primary return metric excludes primes by its definition, rather than an outlier filter. No JIT warning appeared during measurement; the cause of that prime spike is not established.
