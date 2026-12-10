# Interleaved real-GPU policy comparison

Paired comparisons use lru as the reference under sustained idle cache pressure with a common CPU tier.

Policies: lru, statevalue, statevalue_fixed_probability. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 workloads (2 paired replays per workload) of 16 independent sessions with three requests each. 864 measured requests (576 returning), plus 144 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| heldout_trace | lru | 78.12 | 126.30 | 35.3 | 64.7 |
| heldout_trace | statevalue | 80.38 | 143.85 | 38.0 | 62.0 |
| heldout_trace | statevalue_fixed_probability | 80.96 | 128.57 | 34.6 | 65.4 |

Positive paired savings favor the named policy over lru. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Held-out FreeInference tool chains with synthetic token IDs and a stable shared prefix per session. Observed end-to-next-start gaps set the logical clock. Session starts are spread within ten seconds. Inference takes zero logical time and TTFT is measured in real GPU wall time.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/heldout-trace-01`.

## Held-out workload and findings

The 48 evaluated sessions come from the September 1 file in
`freeinference_trace`. Session IDs were checked against the August 30
calibration file, with zero overlap. The probability table was reused
without refitting. The three disjoint cohorts preserve 96 observed gaps
from 0.221 to 494.658 seconds, with a median of 1.837 seconds.

Each session contributes a three-request tool chain. Its stable prefix
comes from the block-ID prefix shared by all three source requests.
The replay maps two synthetic tokens per source block, rounds down to
16-token blocks, and caps the prefix at 4,096 tokens. The cap applies to
23 sessions. Session starts are placed within a controlled ten-second
window and the GPU executes requests serially. Thus the measured TTFT
belongs to this trace-derived workload with reconstructed prompts and
controlled cross-session arrivals.

| Policy | Mean return TTFT | p95 return TTFT | Returns needing CPU restore | CPU restored tokens | GPU prefix tokens |
|---|---:|---:|---:|---:|---:|
| Native LRU | 78.12 ms | 126.30 ms | 136 / 192 | 391,264 | 35.30% |
| StateValue | 80.38 ms | 143.85 ms | 116 / 192 | 375,168 | 37.96% |
| Fixed tool probability | 80.96 ms | 128.57 ms | 124 / 192 | 395,200 | 34.65% |

Both StateValue policies are faster than LRU in two of six matched
replays. Original StateValue reduces the number of returns that restore
from CPU by 20, and reduces the number of restored tokens by 4.1%.
Its mean TTFT is 2.9% higher than LRU and its p95 is 13.9% higher.
The fixed probability variant has a higher mean than original StateValue
by 0.58 ms, a lower pooled p95, and splits the six pair comparisons against
original StateValue evenly. These results show a cache-placement benefit
from original StateValue on these sessions, with no observed latency
benefit over LRU. The ranking between the two StateValue variants depends
on the metric and workload.

Each policy occupied each execution position twice. The 288 distinct
return cases matched their token paths across the two orders. The run
contains 864 measured and 144 excluded warmup requests with zero
preemptions. See `session_manifest.csv` for the frozen source-derived
metadata, `trace_validation.json` for the replay checks, and `paired.csv`
for all paired comparisons.
