# Recovery-cost profile (Qwen2.5-1.5B)

What does a returning request pay on each path back to its prefix? The three
paths are GPU reuse (retain), restore from the LMCache CPU copy (offload) and
full recomputation (discard). These medians are the ΔC term of the StateValue
score and the latency model of the offline screens.

**Method.** One RTX A6000, 256 MiB GPU KV and a 4 GiB CPU tier. Prefixes of
512, 1,024, 2,048 and 4,096 tokens, three paths each, 10 measured repeats per
condition after 2 excluded warm-ups, in rotated order with one request at a
time. Each query appends 16 tokens and generates 32. Every sample's path is
verified with GPU/CPU hit counters and restore logs, and no sample is dropped.
TTFT runs from the HTTP request to the first streamed text.

| Prefix tokens | KV payload | GPU reuse | CPU restore | Recompute |
|---:|---:|---:|---:|---:|
| 512 | 14 MiB | 15.98 ms | 20.39 ms | 26.84 ms |
| 1,024 | 28 MiB | 16.84 ms | 23.00 ms | 40.80 ms |
| 2,048 | 56 MiB | 19.61 ms | 27.85 ms | 78.61 ms |
| 4,096 | 112 MiB | 23.09 ms | 36.89 ms | 163.69 ms |

Medians of 10; every IQR is at most 1.6 ms wide (`samples.csv`, `results.json`). Paired
savings at 4,096 tokens: a restore saves 126 ms over recomputing, and GPU
reuse saves 14 ms more. Per MiB, keeping on GPU instead of restoring is worth
0.31 ms at 512 tokens and 0.13 ms at 4,096. Short prefixes are worth more per
byte.

Limits: single GPU, one isolated prefix, one server lifetime. The figures are
end-to-end TTFT with no kernel or PCIe breakdown, and they exclude the cost of
storing the CPU copy.

**Run.** On a GPU node:

```bash
python scripts/action_demo.py --profile --output runs/recovery-profile/profile-01
python scripts/recovery_profile_report.py --run runs/recovery-profile/profile-01 \
  --output runs/recovery-profile/profile-01/report
```

The report contains `results.json`, `samples.csv` and the figure kept here.
