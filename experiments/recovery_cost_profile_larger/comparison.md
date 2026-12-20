# Recovery cost by model size

Median TTFT (ms) of 10 verified samples per condition; same frozen token IDs, one request at a time.
GPU KV budgets give each model about the same token capacity (the 1.5B profile used 256 MiB, 9,360 tokens).

| Model | KV per token | Prefix | Payload | Keep | Restore | Recompute | Restore − keep | Recompute − restore |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct | 28 KiB | 512 | 14 MiB | 16.0 | 20.4 | 26.8 | 4.4 | 6.4 |
| Qwen2.5-1.5B-Instruct | 28 KiB | 1,024 | 28 MiB | 16.8 | 23.0 | 40.8 | 6.5 | 17.3 |
| Qwen2.5-1.5B-Instruct | 28 KiB | 2,048 | 56 MiB | 19.6 | 27.9 | 78.6 | 8.3 | 50.7 |
| Qwen2.5-1.5B-Instruct | 28 KiB | 4,096 | 112 MiB | 23.1 | 36.9 | 163.7 | 14.0 | 126.1 |
| Qwen2.5-14B-Instruct | 192 KiB | 512 | 96 MiB | 51.8 | 63.0 | 161.4 | 11.2 | 98.4 |
| Qwen2.5-14B-Instruct | 192 KiB | 1,024 | 192 MiB | 53.3 | 69.5 | 282.3 | 16.0 | 213.1 |
| Qwen2.5-14B-Instruct | 192 KiB | 2,048 | 384 MiB | 57.0 | 82.6 | 580.0 | 25.3 | 497.7 |
| Qwen2.5-14B-Instruct | 192 KiB | 4,096 | 768 MiB | 62.3 | 107.0 | 1186.6 | 44.4 | 1079.1 |

The two gap columns are medians of paired per-round differences, so they need not equal the difference of the medians.
