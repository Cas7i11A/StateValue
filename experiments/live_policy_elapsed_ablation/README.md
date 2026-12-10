# Interleaved real-GPU policy comparison

Paired comparisons use statevalue as the reference under sustained idle cache pressure with a common CPU tier.

Policies: statevalue, statevalue_fixed_probability. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 workloads (2 paired replays per workload) of 16 independent synthetic sessions with three requests each. 576 measured requests (384 returning), plus 96 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| mixed | statevalue | 79.69 | 137.89 | 34.7 | 65.3 |
| mixed | statevalue_fixed_probability | 76.98 | 130.33 | 34.7 | 65.3 |

Positive paired savings favor the named policy over statevalue. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Uniform prefixes, when selected, are 4096 tokens. Mixed prefixes are balanced 512/1024/2048/4096 tokens. All sessions are primed before returns. Synthetic lognormal gaps (*Search median 2 s, *Wait/Poll median 20 s, log-space sigma 1) are shared across policies and length mixes at each seed. Synthetic event timestamps set the policy clock. Requests start and finish at the same logical timestamp; CUDA inference is timed in real time. All primes occur at logical time zero. The evaluated workloads are synthetic.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/elapsed-ablation-01`.

## Elapsed waiting time ablation

The fixed variant takes the age-zero probability for each tool category,
while the original conditions on elapsed waiting time. The fixed
probabilities for this frozen ten-second table are 93.29% for Search and
52.42% for Wait/Poll. Both arms retain the same KV size divisor and recovery
cost model. Each of three mixed-length seeds ran in both policy orders.

| Metric | Original StateValue | Fixed tool probability |
|---|---:|---:|
| Mean return TTFT | 79.69 ms | 76.98 ms |
| p95 return TTFT | 137.89 ms | 130.33 ms |
| Returning prefix tokens reused on GPU | 34.75% | 34.75% |
| CPU restored tokens | 240,544 | 240,544 |
| Returning requests involving CPU restore | 108 / 192 | 98 / 192 |

The fixed variant reduced mean return TTFT in four of six pairs. Its mean
was 3.4% lower and its pooled p95 was 5.5% lower. It changed the token
split for 24 of 192 matched returns, while the original reproduced all
192 splits from the size ablation. Both policies reproduced their own
token splits across the two orders.

The same number of tokens was restored overall, spread over fewer returns
with the fixed variant. The shift was concentrated in the Wait/Poll group
(68 to 58 returns requiring restoration), while Search stayed at 40.
In the length breakdown, 512-token returns involving CPU restore fell
from 12 to zero, and 1024-token returns increased from 18 to 20.
These results show no observed benefit from updating probability by
elapsed waiting time in this controlled workload. The paired results vary
and do not establish the latency effect on held-out real agent sessions.

See `elapsed_effect_by_length.pdf` and `elapsed_effect_by_length.csv` for
length results, `elapsed_effect_by_tool.csv` for the tool breakdown, and
`paired.csv` for the six pairs.
