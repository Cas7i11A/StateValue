# Recovery-cost profile on a larger model

## Purpose

Check how the three recovery paths (keep on GPU, restore from CPU, recompute) scale with model size,
using the procedure of `experiments/recovery_cost_profile/` (Qwen2.5-1.5B). Measures cost only; no
policy is replayed.

## Method

`sbatch experiments/recovery_cost_profile_larger/job.sh` (Slurm job 14358827, node ins089, one RTX
A6000, Dec 11 2026). Qwen2.5-14B-Instruct, FP16, revision `cf98f3b3`. `make_plan.py` copies the frozen
1.5B probe plan, keeping its token IDs (the tokenizer vocabulary is identical, checked by digest) and
replacing the model fields. The GPU KV budget is scaled to the same token capacity: 1,755 MiB holds
9,360 tokens, as 256 MiB does for 1.5B. Everything else is unchanged: 4 GiB LMCache CPU tier, four
prefix lengths, 2 excluded warmups and 10 measured repeats per condition, every path verified by hit
counters. The only code changes are that `statevalue.sh` takes the model from `STATEVALUE_MODEL`
(default 1.5B) and the report labels model and budget from the run config.

Report: `qwen2.5-14b/`. Raw run: `runs/recovery-profile/profile-qwen2.5-14b-20261211-022159.tar.gz`.
Comparison with 1.5B: `comparison.md` (`python compare.py`).

## Result

All 120 measured samples passed path verification; 0 JIT warnings after warmup.

| Prefix 4,096 tokens | 1.5B | 14B | Ratio |
|---|---:|---:|---:|
| KV payload | 112 MiB | 768 MiB | 6.9× |
| Keep (median TTFT) | 23.1 ms | 62.3 ms | 2.7× |
| Restore | 36.9 ms | 107.0 ms | 2.9× |
| Recompute | 163.7 ms | 1,186.6 ms | 7.2× |
| Restore − keep (paired median) | 14.0 ms | 44.4 ms | 3.2× |
| Recompute − restore (paired median) | 126.1 ms | 1,079.1 ms | 8.6× |

Recompute grows much faster than restore, so the CPU copy is worth far more at 14B (recompute is 11×
a restore, against 4.4× at 1.5B). The saving from keeping on GPU instead of restoring triples in
milliseconds but stays about the same relative to the request (restore/keep 1.72 against 1.60).

## Limits

Same as the 1.5B profile: single GPU, isolated single prefix, one server lifetime, end-to-end TTFT
without component attribution. No policy replay on 14B, so savings for 14B are projections from the
bound, not measurements.
