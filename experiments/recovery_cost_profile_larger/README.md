# Recovery-cost profile on Qwen2.5-14B

The procedure of `../recovery_cost_profile/` on Qwen2.5-14B-Instruct (FP16,
revision `cf98f3b3`, one RTX A6000). `make_plan.py` reuses the 1.5B probe
plan's token IDs; the vocabulary is identical, checked by digest. The GPU KV
budget is scaled to the same token capacity: 1,755 MiB holds 9,360 tokens, as
256 MiB does for 1.5B. All 120 measured samples passed path verification.

| Prefix 4,096 tokens | 1.5B | 14B | Ratio |
|---|---:|---:|---:|
| KV payload | 112 MiB | 768 MiB | 6.9× |
| GPU reuse (median TTFT) | 23.1 ms | 62.3 ms | 2.7× |
| CPU restore | 36.9 ms | 107.0 ms | 2.9× |
| Recompute | 163.7 ms | 1,186.6 ms | 7.2× |
| Restore − reuse (paired median) | 14.0 ms | 44.4 ms | 3.2× |
| Recompute − restore (paired median) | 126.1 ms | 1,079.1 ms | 8.6× |

Recompute grows much faster than restore. At 14B a recompute costs 11
restores, against 4.4 at 1.5B, so a miss without a CPU tier costs far more.
`../policy_iteration/` uses this profile for the 14B projection.

Report: `qwen2.5-14b/`; all lengths are compared in `comparison.md`
(`python compare.py`). Run: `sbatch experiments/recovery_cost_profile_larger/job.sh`.
