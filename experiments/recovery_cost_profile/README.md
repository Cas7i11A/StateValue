# Recovery-cost profiling

## Purpose

Measure how the end-to-end cost of GPU reuse, CPU restoration and full prefix recomputation changes with prefix length. The measurements provide candidate recovery-cost inputs for future policies; they do not evaluate StateValue.

## Method

Run: `runs/recovery-profile/profile-01`. Model and exact versions are recorded in `results.json`.

Four lengths, three paths, 10 measured repetitions per condition, after 2 excluded warmups per condition. Cyclically rotated length/path order; one request at a time. All measured and warmup paths are verified using GPU/CPU hit counters, restored-token logs, prefill counters and fixed token counts. All observations are retained.

120 formal samples; 24 excluded warmup samples; 288 successful priming/reuse requests. GPU KV budget: 256 MiB; CPU: 4 GiB. Each reuse query appends 16 tokens and generates exactly 32 tokens at seed 42.

TTFT starts immediately before the HTTP request and ends at the first nonempty SSE text chunk. It excludes priming, resets, quiescence polling and service startup. All three paths use the same enabled LMCache connector. CPU storage/lookup/restore and GPU execution may overlap; no component-level attribution is made.

## Results

| Prefix tokens | Path | n | Median TTFT (ms) | IQR (ms) | Min–max (ms) |
|---:|---|---:|---:|---:|---:|
| 512 | retain | 10 | 15.98 | 15.59–16.32 | 15.41–16.46 |
| 512 | offload | 10 | 20.39 | 20.23–20.70 | 20.09–21.01 |
| 512 | discard | 10 | 26.84 | 26.61–27.11 | 26.42–27.32 |
| 1024 | retain | 10 | 16.84 | 16.68–16.93 | 16.00–18.27 |
| 1024 | offload | 10 | 23.00 | 22.77–23.56 | 22.12–24.29 |
| 1024 | discard | 10 | 40.80 | 40.36–40.95 | 40.07–41.62 |
| 2048 | retain | 10 | 19.61 | 19.20–19.89 | 18.88–21.47 |
| 2048 | offload | 10 | 27.85 | 27.53–27.99 | 27.38–28.08 |
| 2048 | discard | 10 | 78.61 | 78.06–79.06 | 77.64–82.68 |
| 4096 | retain | 10 | 23.09 | 22.87–24.41 | 22.67–25.79 |
| 4096 | offload | 10 | 36.89 | 36.42–37.89 | 35.92–38.55 |
| 4096 | discard | 10 | 163.69 | 162.98–163.96 | 162.45–164.09 |

## Paired recovery savings

For each length and round, subtract the path's TTFT from full-recompute TTFT. Negative observations are retained. Medians are descriptive, without significance or generalization claims.

| Prefix tokens | Payload MiB | CPU vs recompute saves (ms) | GPU vs recompute saves (ms) | GPU vs CPU saves (ms) |
|---:|---:|---:|---:|---:|
| 512 | 14.0 | 6.36 | 10.81 | 4.39 |
| 1024 | 28.0 | 17.33 | 24.11 | 6.47 |
| 2048 | 56.0 | 50.67 | 59.13 | 8.26 |
| 4096 | 112.0 | 126.08 | 140.23 | 13.98 |

For a future GPU-versus-CPU retention decision, the relevant returning-request saving is CPU-restore TTFT minus GPU-reuse TTFT. For a CPU-versus-discard decision, it is recompute TTFT minus CPU-restore TTFT. The choice of alternative therefore changes the cost term; neither difference alone determines placement without return probability and capacity opportunity costs.

## Interpretation limits

- Single GPU, one model, synthetic fixed prefix per length, no competing requests.
- One server lifetime; ten repeated observations are not ten independent server restarts.
- All paths use the same enabled LMCache connector, including full recompute misses.
- End-to-end first-nonempty-text latency, not isolated kernel or PCIe transfer time.
- Priming, GPU invalidation, CPU clearing and offload storage costs are outside timing.
- Payload MiB excludes allocator overhead and the appended suffix/output blocks.
- No StateValue policy, return-probability prediction, or system-throughput claim.
- No outlier removal; IQR is descriptive dispersion, not a confidence interval.

Inference-time JIT warnings recorded after warmup: 0. This refers only to messages emitted by vLLM's JIT monitor.

The figure shows medians, interquartile bands and every measured sample. A pure transfer cost, total proactive-offload cost, probability-weighted policy value and benefit to competing requests remain unmeasured.


## Interpretation

Purpose: obtain empirical recovery-cost inputs, rather than merely confirm that three actions execute.

Across the tested 512–4096 token prefixes, the median full-recompute TTFT rose from 26.84 to 163.69 ms; CPU restoration rose from 20.39 to 36.89 ms. GPU reuse rose from 15.98 to 23.09 ms. These patterns describe this model, prefix and serving setup.

At 4096 prefix tokens, CPU restoration saved 126.08 ms relative to recomputation (median of round-paired differences). GPU reuse saved 13.98 ms relative to CPU restoration, and 140.23 ms relative to recomputation. These are different alternatives, and must not be conflated in a value score.

The computed FP16 KV payload is 14 MiB at 512 tokens and 112 MiB at 4096 tokens. The GPU-over-CPU saving per payload MiB was 0.313 and 0.125 ms/MiB respectively. Absolute recovery savings alone therefore do not express savings per byte. Payload is calculated from model geometry and excludes allocator overhead; the configured GPU pool remains 256 MiB.

These measurements support using context-dependent, tier-dependent recovery costs as inputs to a retention policy. They do not establish StateValue effectiveness or choose a placement: return probability, competing-request costs and capacity pressure still matter. All paths have an enabled LMCache connector, and offload uses an already stored CPU copy. Initial storage, cache-control operations and pure transfer duration are outside this measurement.

120 formal samples (10 per condition), 24 excluded warmups, 288 successful requests, 40 passing tests. No measured samples were removed. No vLLM inference-time JIT warnings were recorded after warmup.
