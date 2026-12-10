# Interleaved real-GPU policy comparison

Paired comparisons use lru as the reference under sustained idle cache pressure with a common CPU tier.

Policies: lru, statevalue, statevalue_full_prefix. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 workloads (2 paired replays per workload) of 16 independent sessions with three requests each. 864 measured requests (576 returning), plus 144 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| heldout_trace | lru | 88.84 | 166.18 | 24.2 | 75.8 |
| heldout_trace | statevalue | 81.34 | 132.37 | 29.2 | 70.8 |
| heldout_trace | statevalue_full_prefix | 83.94 | 148.93 | 29.7 | 70.3 |

Positive paired savings favor the named policy over lru. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Held-out FreeInference tool chains with synthetic token IDs and a stable shared prefix per session. Observed end-to-next-start gaps set the logical clock. Session starts are spread within ten seconds. Inference takes zero logical time and TTFT is measured in real GPU wall time.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/full-prefix-heldout-01`.

## Whole-prefix retention bonus

The new policy adds `p × 10 ms / block MiB` to the base StateValue
priority when selecting the first victim from an intact idle prefix
with an existing CPU copy. Remaining blocks lose the bonus as soon
as the first victim is selected. The 10 ms heuristic was fixed before
evaluation and informed by the partial recovery sweep.

The September 2 trace file contributed 48 sessions in three disjoint
cohorts with 96 preserved within-session gaps. Session identities in
the August 30 calibration and September 1 prior evaluation files were
excluded. Prompts are reconstructed from common source prefixes with
synthetic tokens and a 4096-token cap. Session arrivals are arranged
in a 10-second window and inference is serial. All policies share the
same frozen probability table, inputs, and 256 MiB GPU and 4 GiB CPU
budgets.

| Policy | Mean return TTFT | p95 return TTFT | Returns needing CPU restore | CPU restored tokens | Decision time per request |
|---|---:|---:|---:|---:|---:|
| Native LRU | 88.84 ms | 166.18 ms | 152 / 192 | 474,560 | — |
| Original StateValue | 81.34 ms | 132.37 ms | 138 / 192 | 443,712 | 0.90 ms |
| Whole-prefix bonus | 83.94 ms | 148.93 ms | 144 / 192 | 440,480 | 1.43 ms |

The new policy is 5.5% faster than LRU by pooled mean, winning four of
six comparisons. Original StateValue has a lower pooled mean and p95
than both alternatives and wins five of six comparisons against LRU.
Relative to original StateValue, the new policy restores 3,232 fewer
tokens but requires recovery on six more requests. Mean TTFT is 3.2%
higher, p95 is 12.5% higher, and decision time adds 0.53 ms per request.
The mean comparison against original StateValue splits evenly, three
wins and three losses. The aggregate tradeoff does not support making
this heuristic the default. These results describe this cohort and do
not isolate the contribution of selector overhead to total latency.

All 288 unique return cases reproduced their token splits across both
orders. All 864 measured requests and 144 warmups passed cache token
accounting and CPU log checks, with zero preemptions. Subsequent work
can retain the original policy as the default and treat this test as a
boundary case for the whole-prefix bonus. See `full_prefix_pairs.csv`
for the six matched comparisons against both references.

## Matched recovery path changes

Per return, the whole-prefix bonus avoided CPU restoration in 18 cases
and introduced it in 24. Another 30 cases were full GPU hits in both
arms and 120 restored from CPU in both. This accounts for the net six
additional restore requests, even though the total restored token count
falls by 3,232. The cases that began to require a restore were 25.44 ms
slower on average, while those that stopped requiring a restore were
25.69 ms faster. These groups describe path changes under the two
policies and can still reflect measurement variability. The 192
matched returns count both run orders of the same sessions.

See `restore_transitions.csv` for the matched breakdown.
