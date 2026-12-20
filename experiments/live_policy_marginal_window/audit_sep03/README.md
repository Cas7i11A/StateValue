# Interleaved real-GPU policy comparison

Paired comparisons use lru as the reference under sustained idle cache pressure with a common CPU tier.

Policies: lru, statevalue, statevalue_marginal. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 1 workloads (1 paired replays per workload) of 16 independent sessions with three requests each. 144 measured requests (96 returning), plus 144 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| heldout_trace | lru | 51.84 | 62.17 | 30.1 | 69.9 |
| heldout_trace | statevalue | 56.12 | 77.27 | 31.7 | 68.3 |
| heldout_trace | statevalue_marginal | 51.90 | 63.25 | 30.1 | 69.9 |

This diagnostic run includes instrumented counterfactual calculations in the marginal arm. Use its candidate and rejection counts for diagnosis, and use audit-free runs for latency comparisons.

Positive paired savings favor the named policy over lru. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Held-out FreeInference tool chains with synthetic token IDs and a stable shared prefix per session. Observed end-to-next-start gaps set the logical clock. Session starts are spread within ten seconds. Inference takes zero logical time and TTFT is measured in real GPU wall time.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/marginal-audit-sep03-retry-01`.
