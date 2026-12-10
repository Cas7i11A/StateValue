# Interleaved real-GPU policy comparison

Paired comparisons use lru as the reference under sustained idle cache pressure with a common CPU tier.

Policies: lru, fixed_ttl, mean_duration, statevalue. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 workloads (2 paired replays per workload) of 16 independent sessions with three requests each. 1152 measured requests (768 returning), plus 192 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| heldout_trace | lru | 76.42 | 129.33 | 24.1 | 75.9 |
| heldout_trace | fixed_ttl | 82.30 | 148.35 | 20.0 | 80.0 |
| heldout_trace | mean_duration | 78.40 | 121.12 | 26.0 | 74.0 |
| heldout_trace | statevalue | 80.97 | 126.80 | 23.4 | 76.6 |

Positive paired savings favor the named policy over lru. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Held-out FreeInference tool chains with synthetic token IDs and a stable shared prefix per session. Observed end-to-next-start gaps set the logical clock. Session starts are spread within ten seconds. Inference takes zero logical time and TTFT is measured in real GPU wall time.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/heldout-four-01`.

## Frozen held-out comparison

The source is the September 4 file in `freeinference_trace`. The evaluation
has 48 sessions, with no session ID overlap with the August 30 calibration
file or earlier evaluation files. It preserves 96 source return gaps
(0.216 to 142.331 seconds, median 1.786 seconds). The replay reconstructs
a common prefix with synthetic token IDs, caps it at 4096 tokens, and
places session starts within a controlled ten-second window. Inference
executes serially. All arms use 256 MiB GPU KV, 4 GiB CPU KV, and the
same pinned Qwen2.5 model. Fixed TTL uses 10 seconds. The StateValue
return model and Mean-duration statistics are reused unchanged from the
August 30 calibration. Each session cohort runs both policy orders.

| Policy | Mean TTFT | p95 TTFT | Returns requiring CPU restore | Restored tokens | Decision time per request |
|---|---:|---:|---:|---:|---:|
| Native LRU | 76.42 ms | 129.33 ms | 156 / 192 | 491,296 | 0.00 ms |
| Fixed TTL | 82.30 ms | 148.35 ms | 162 / 192 | 518,016 | 0.18 ms |
| Mean-duration | 78.40 ms | 121.12 ms | 146 / 192 | 479,232 | 0.65 ms |
| StateValue | 80.97 ms | 126.80 ms | 148 / 192 | 495,680 | 0.92 ms |

Native LRU has the lowest pooled mean. Mean-duration has the lowest
pooled p95 and the fewest returns requiring restoration. Its mean TTFT
is 2.6% higher than LRU, while its p95 is 6.3% lower. It also has lower
mean and p95 TTFT, fewer restore requests, and fewer transferred tokens
than StateValue on this workload.

StateValue avoids eight restore requests relative to LRU but transfers
4,384 more tokens. Its mean TTFT is 6.0% higher and its pooled p95 is
2.0% lower. It has a lower mean in two of six pairs, one by approximately
0.01 ms. The fixed TTL expires 5,908 GPU blocks across all measured
requests and has higher pooled mean and p95 TTFT than LRU. These results
are descriptive for the replayed sessions and this TTL threshold.

All 384 distinct policy and return cases reproduce their GPU, CPU, and
recomputed token counts across opposite orders. The 1,152 measured
requests and 192 warmups pass cache accounting and CPU log checks, with
zero active preemptions and zero measurement JIT warnings.

The compact figure `heldout_four_policy_comparison.pdf` is sized for the
two-page report. `session_manifest.csv` records the frozen inputs,
`trace_validation.json` records the separation checks, and `paired.csv`
contains all six comparisons per policy. The detailed four-panel figure
is `live_policy_comparison.pdf`.
