# Interleaved real-GPU policy comparison

Paired comparisons use lru as the reference under sustained idle cache pressure with a common CPU tier.

Policies: lru, mean_duration, statevalue. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 workloads (2 paired replays per workload) of 16 independent sessions with three requests each. 864 measured requests (576 returning), plus 144 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| heldout_trace | lru | 73.13 | 124.83 | 42.0 | 58.0 |
| heldout_trace | mean_duration | 74.07 | 119.74 | 27.3 | 72.7 |
| heldout_trace | statevalue | 70.84 | 136.94 | 41.0 | 59.0 |

Positive paired savings favor the named policy over lru. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Held-out FreeInference tool chains with synthetic token IDs and a stable shared prefix per session. Observed end-to-next-start gaps set the logical clock. Session starts are spread within ten seconds. Inference takes zero logical time and TTFT is measured in real GPU wall time.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/mean-duration-heldout-01`.

## Replication on September 5 sessions

The replication keeps 256 MiB GPU KV, 4 GiB LMCache, the pinned
Qwen2.5 checkpoint, the logical replay clock, and the August 30 fitted
statistics and recovery profile. The source is the September 5 file in
`freeinference_trace`. It contributes 48 previously unused sessions and
96 observed waits. Shared prefixes are reconstructed using synthetic
tokens with a 4096-token cap. Session starts are arranged within a
controlled ten-second window. Requests execute serially. There are
three arms instead of the four used on September 4.

| Trace | Policy | Mean return TTFT | p95 return TTFT | CPU restore requests | CPU restored tokens |
|---|---|---:|---:|---:|---:|
| Sep 4 | Native LRU | 76.42 ms | 129.33 ms | 156 / 192 | 491,296 |
| Sep 4 | Mean-duration | 78.40 ms | 121.12 ms | 146 / 192 | 479,232 |
| Sep 4 | StateValue | 80.97 ms | 126.80 ms | 148 / 192 | 495,680 |
| Sep 5 | Native LRU | 73.13 ms | 124.83 ms | 120 / 192 | 374,176 |
| Sep 5 | Mean-duration | 74.07 ms | 119.74 ms | 138 / 192 | 469,536 |
| Sep 5 | StateValue | 70.84 ms | 136.94 ms | 122 / 192 | 381,024 |

The pooled p95 ranking replicates: Mean-duration has the lowest pooled
p95 on both dates. On September 5 it is 4.1% below LRU and 12.6% below
StateValue. The paired p95 is lower than LRU in three of six comparisons
on both dates, so the pooled p95 difference should not be described as
a uniform benefit.

The earlier mean and recovery advantage over StateValue does not
replicate. On September 4, Mean-duration wins four of six mean TTFT
pairs against StateValue. On September 5 it wins one of six, has a
higher pooled mean, and needs the most CPU restores of the three arms.
It restores 88,512 more tokens than StateValue. The aggregate tail
improvement therefore coexists with more restoration on the new
workload. The comparison does not establish which mechanism drives the
tail result. Policy order is controlled within each date, and absolute
latency and recovery levels should be interpreted in the context of
each workload.

All 864 measured requests and 144 warmups pass cache accounting and
CPU log checks. All 288 distinct policy and return cases reproduce their
token splits in the reverse order. There are zero active preemptions and
zero measurement JIT warnings. See `across_dates.csv`,
`direct_mean_duration_pairs.csv`, and `mean_duration_replication.pdf`.
