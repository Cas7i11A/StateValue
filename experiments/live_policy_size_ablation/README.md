# Size normalization ablation

Does dividing the StateValue score by prefix size matter? Two arms share the
return probability, recovery profile, allocator, replay schedule and budgets.
`statevalue_no_size` only drops the division by KV bytes.

**Setup.** Qwen2.5-1.5B FP16, 256 MiB GPU KV and a 4 GiB LMCache write-through
tier. The workload is synthetic. Three seeds of 16 sessions, three requests
each, with prefixes of 512 to 4,096 tokens. Lognormal gaps: Search with median
2 s, Wait/Poll with median 20 s, σ = 1. Each seed runs one pair in each order
after a common warm-up: 576 measured requests, 192 returns per arm.

| Metric | StateValue | Without size normalization |
|---|---:|---:|
| Mean return TTFT | 80.64 ms | 83.86 ms |
| p95 return TTFT | 131.51 ms | 147.86 ms |
| Returning prefix tokens reused on GPU | 34.75% | 34.98% |
| Returns needing a CPU restore | 108 / 192 | 162 / 192 |
| GPU reuse, 512-token prefixes | 75.00% | 4.17% |
| GPU reuse, 4,096-token prefixes | 25.16% | 54.57% |

Without the divisor, GPU space goes to the largest prefixes. Restored tokens
barely change, but 50% more returns need a restore, and the mean is 4.0%
slower (4 of 6 pairs). The extra restores fit the slower mean, since a
restore pays a fixed entry cost, but this run does not isolate that cause.
Size normalization stays in the score.

Files: `paired.csv` (six pairs), `size_effect_by_length.{csv,pdf}`,
`size_validation.json` (placement checks), `results.json`. Raw run:
`runs/live-policy/size-ablation-01`.
