# Recovery-cost profiling

## Purpose

Measure how the end-to-end cost of GPU reuse, CPU restoration and full prefix recomputation changes with prefix length. The measurements provide candidate recovery-cost inputs for future policies; they do not evaluate StateValue.

## Method

Run: `/local/slurm-job-14358827/profile-qwen2.5-14b-20261211-022159`. Model and exact versions are recorded in `results.json`.

Four lengths, three paths, 10 measured repetitions per condition, after 2 excluded warmups per condition. Cyclically rotated length/path order; one request at a time. All measured and warmup paths are verified using GPU/CPU hit counters, restored-token logs, prefill counters and fixed token counts. All observations are retained.

120 formal samples; 24 excluded warmup samples; 288 successful priming/reuse requests. GPU KV budget: 1755 MiB; CPU: 4 GiB. Each reuse query appends 16 tokens and generates exactly 32 tokens at seed 42.

TTFT starts immediately before the HTTP request and ends at the first nonempty SSE text chunk. It excludes priming, resets, quiescence polling and service startup. All three paths use the same enabled LMCache connector. CPU storage/lookup/restore and GPU execution may overlap; no component-level attribution is made.

## Results

| Prefix tokens | Path | n | Median TTFT (ms) | IQR (ms) | Min–max (ms) |
|---:|---|---:|---:|---:|---:|
| 512 | retain | 10 | 51.78 | 51.66–52.04 | 51.54–52.18 |
| 512 | offload | 10 | 62.99 | 62.63–63.26 | 61.78–66.49 |
| 512 | discard | 10 | 161.40 | 160.68–162.27 | 160.11–162.80 |
| 1024 | retain | 10 | 53.30 | 53.20–53.54 | 53.02–54.18 |
| 1024 | offload | 10 | 69.50 | 68.27–70.35 | 66.72–71.26 |
| 1024 | discard | 10 | 282.33 | 281.79–282.91 | 281.59–283.22 |
| 2048 | retain | 10 | 56.97 | 55.88–57.53 | 55.46–59.27 |
| 2048 | offload | 10 | 82.60 | 82.16–83.65 | 80.50–84.29 |
| 2048 | discard | 10 | 580.03 | 577.06–581.31 | 572.97–583.56 |
| 4096 | retain | 10 | 62.34 | 62.18–62.72 | 61.55–64.04 |
| 4096 | offload | 10 | 107.02 | 106.21–107.50 | 105.93–108.37 |
| 4096 | discard | 10 | 1186.61 | 1183.72–1193.09 | 1181.39–1206.09 |

## Paired recovery savings

For each length and round, subtract the path's TTFT from full-recompute TTFT. Negative observations are retained. Medians are descriptive, without significance or generalization claims.

| Prefix tokens | Payload MiB | CPU vs recompute saves (ms) | GPU vs recompute saves (ms) | GPU vs CPU saves (ms) |
|---:|---:|---:|---:|---:|
| 512 | 96.0 | 98.43 | 109.63 | 11.16 |
| 1024 | 192.0 | 213.12 | 229.03 | 16.03 |
| 2048 | 384.0 | 497.71 | 522.19 | 25.34 |
| 4096 | 768.0 | 1079.09 | 1124.01 | 44.37 |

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
