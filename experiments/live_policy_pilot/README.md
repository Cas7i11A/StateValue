# Real GPU policy pilot

## Experiment

Native vLLM block LRU versus StateValue ordering of the real GPU free-block queue. The model executes on the GPU and the selected blocks really lose prefix-cache residency. No installed vLLM files are changed. LRU ordering is unchanged; both arms have the same registration/allocation instrumentation.

GPU: NVIDIA RTX A6000; model Qwen2.5-1.5B FP16 at the recorded revision; GPU KV 256 MiB; usable cache 9344 tokens; **CPU budget 0**. Synchronous in-process vLLM, eager execution, one request at a time, 32 output tokens, seed 42. TTFT is engine submission to the first returned token, not HTTP or the earlier SSE timing definition.

10 paired measurement rounds per case after 2 excluded warmup rounds. Each trial cold-resets prefix caching, requests A, B, C, then a returning prefix with a new 16-token suffix. Arm order alternates across rounds. Compilation/model startup are outside measurement; policy control overhead during allocation is included.

A has synthetic fast-tool metadata (*Search), B/C slow-tool metadata (*Wait/Poll). The precomputed H=10s return table and earlier A6000 recovery profile produce the priorities. These are controlled scenarios, not held-out real tool executions or general task-success measurements.

- `pressure_fast_return`: 4096-token prefixes, A is oldest but higher-valued; A returns.
- `pressure_slow_return`: identical pressure, but B returns; a failure/boundary case for the value choice.
- `fits_control`: 2048-token prefixes; all A/B/C prefixes fit and A returns.

## Measured results

| Case | Policy | Return TTFT median ms | Return latency median ms | GPU prefix reuse % | New prefill tokens/return | Policy ms/request |
|---|---|---:|---:|---:|---:|---:|
| pressure_fast_return | lru | 99.429 | 535.005 | 26.95 | 3008.0 | 0.0000 |
| pressure_fast_return | statevalue | 31.118 | 480.530 | 100.00 | 16.0 | 0.2179 |
| pressure_slow_return | lru | 31.275 | 471.654 | 100.00 | 16.0 | 0.0000 |
| pressure_slow_return | statevalue | 99.905 | 546.016 | 27.34 | 2992.0 | 0.2625 |
| fits_control | lru | 30.092 | 473.796 | 100.00 | 16.0 | 0.0000 |
| fits_control | statevalue | 29.123 | 466.295 | 100.00 | 16.0 | 0.0000 |

GPU reuse is the fraction of the returning prefix's tokens, not a binary request hit rate. `metrics.csv` also contains eviction counts, common-hook overhead, allocated/reserved CUDA bytes, logical cached bytes, preemptions and serial workload requests/s. The last metric includes fixed tool-gap sleeps and is not saturated serving throughput.

## Interpretation and limits

The favorable case tests whether a probability/cost score can preserve an old valuable prefix under real memory pressure. The reverse-return case tests the cost of a wrong priority. The fitting control checks for unnecessary cache-path changes. All three cases must be reported; a favorable case alone does not establish general policy superiority.

This minimum experiment isolates GPU retention versus discard. Offload and CPU restoration are inapplicable with a zero CPU budget, rather than measured as a free operation. Selective priority is supported only for these independent full-attention prefixes; general shared-block ownership and concurrent scheduling remain outside this pilot. The earlier recovery-cost profile supplies scoring inputs, while all displayed timings here are newly measured in eager mode.

Raw run: `runs/live-policy/pilot-01`. Config, frozen-input hashes, runtime source snapshot, per-request measurements and exact allocated/evicted block IDs are retained.
