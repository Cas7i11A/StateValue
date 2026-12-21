# Recompute fallback: does the oracle's gain scale with the miss penalty?

With the 4 GiB CPU tier a miss costs a 10–16 ms restore, and even perfect
return labels change the path of only 32–42 of 192 returns
(`../live_policy_oracle/`). Without a CPU tier a miss is recomputed. The recovery
profile gives the following penalties over GPU reuse:

| Prefix tokens | CPU restore | Recompute | Ratio |
| ---: | ---: | ---: | ---: |
| 512 | 4.4 ms | 10.9 ms | 2.5× |
| 1,024 | 6.2 ms | 24.0 ms | 3.9× |
| 2,048 | 8.2 ms | 59.0 ms | 7.2× |
| 4,096 | 13.8 ms | 140.6 ms | 10.2× |

If saving ≈ (miss→hit − hit→miss) × penalty ÷ returns, a larger penalty should
scale the saving from the same kind of placement change.

**Setup.** The September 5 cohorts of `noise_sep05`, with the same return model
and 256 MiB GPU KV, `--cpu-cache none`, three cohorts and both orders. Arms:
`lru`, `statevalue`, `statevalue_oracle_no_end` (known returns),
`statevalue_oracle_eps20` and `statevalue_oracle_eps30`. Two runs on
different nodes: `sep05/` and `sep05_rep2/`. Each has 1,680 requests, passes
validation and has zero preemptions.

## Results

TTFT saved vs LRU, with 95% request-level bootstrap intervals; positive =
faster.

| Return TTFT saved vs LRU | Run 1 | Run 2 | Pooled, tier off | Pooled, tier on (`noise_sep05*`) |
|---|---:|---:|---:|---:|
| LRU miss penalty | 61.8 ms | 72.9 ms | | 9.9, 12.4 ms |
| Known returns (ε = 0) | +6.75 ms | +7.10 ms | **+6.92 [+4.00, +9.83]**, 8.5% | +0.30 [−1.53, +1.61] |
| ε = 0.2 | −1.51 ms | −2.57 ms | −2.04 [−5.15, +1.05] | +1.27 [+0.60, +1.94] |
| ε = 0.3 | −2.31 ms | −3.30 ms | −2.81 [−5.94, +0.30] | +0.24 [−0.46, +0.91] |
| Horizon forecast (fitted) | +0.91 ms | +0.20 ms | +0.55 [−2.01, +3.00] | −0.06 [−0.78, +0.63] |

- Known returns miss 114 times against LRU's 120 (20 miss→hit, 14 hit→miss).
  Each miss→hit return saves 51–61 ms, against 7–10 ms with the tier.
- Known returns are faster in all six cohorts. LRU's mean return TTFT is
  85.8 / 76.6 ms.
- About half of the known-return saving (+3.2 of +6.8 ms in run 1) comes from
  returns whose path did not change. Without a tier a miss is partial, and
  known returns recompute 12.6% fewer prefix tokens.
- Noisy labels, harmless with the tier, lose to LRU without it.

The pooled numbers and intervals are computed by `tier()` in
`figures/make_figures.py`; the per-path split is in `path_decomposition/`.

## Run

`sbatch experiments/live_policy_recompute/job.sh` from the repository root.
Set `RUN_NAME=sep05_rep2` for the repeat. The job fetches the pinned model and
a Matplotlib environment to node-local storage, then calls `run.sh`. The raw
run is archived under `runs/live-policy/`.
