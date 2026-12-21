# TTL baselines: fixed, adaptive per tool, and Mean-duration

Names: in code, `statevalue_seq` is StateValue as described in the paper, `statevalue` is the
horizon-forecast baseline (the same score with P(return within 10 s)), and `belady` is the
next-request oracle.

Is a per-tool timeout enough, without ranking prefixes by recovery value?
Six arms replay the same frozen held-out cohorts:

| Arm | Evicts first |
|---|---|
| LRU | least recently used (vLLM default) |
| Fixed TTL | prefixes idle for more than 10 s |
| Adaptive TTL | prefixes idle past their tool's quantile q of Aug 30 gaps |
| Mean-duration | lowest saving ÷ the tool's mean wait (cost-aware) |
| Horizon forecast | lowest p · ΔC ÷ M, p = P(return within 10 s) (`statevalue`) |
| Known returns | the horizon forecast with the true return label (`statevalue_oracle_no_end`) |

**Adaptive TTL.** q = 0.839, the share of Aug 30 gaps under 10 s, so both TTLs
cover the same 84% of calibration returns. Per-tool TTLs range from 3.7 s
(Read) to 61 s (Wait/Poll). Ask User gets 332 s and Subagent 479 s. Tools with
fewer than 20 gaps or 3 sessions use the pooled 10 s. Expiry invalidates the
expired prefixes' zero-reference blocks before each lookup; capacity eviction
stays LRU. The code is in `statevalue/policies/baselines.py`
(`fit_adaptive_ttls`) and `statevalue/cache/live_priority.py` (`ttl_for`).

**Setup.** Sep 4 and Sep 5, CPU tier on and off, four runs. Each run has three
cohorts, both orders, a logical clock and 256 MiB GPU KV. Every run has 1,728
measured requests, zero preemptions and passes all checks.

## Results

TTFT after a tool call, saved vs LRU in the same run, with 95% bootstrap
intervals; positive = faster. After the comma: misses out of 192 returns.

| Run | LRU | Fixed TTL | Adaptive TTL | Mean-duration | Horizon forecast | Known returns |
|---|---:|---:|---:|---:|---:|---:|
| Sep 4, tier off | 89.9 ms, 156 | −4.1 [−6.9, −1.7], 162 | −2.4 [−4.2, −1.1], 158 | +0.5 [−3.7, +4.6], 154 | +0.7 [−3.5, +4.9], 154 | **+7.2 [+3.4, +11.3]**, 148 |
| Sep 5, tier off | 76.8 ms, 120 | −5.2 [−8.3, −2.5], 126 | −5.3 [−8.4, −2.5], 124 | −13.0 [−17.9, −8.2], 140 | +0.6 [−3.0, +4.5], 124 | **+7.0 [+2.7, +11.5]**, 114 |
| Sep 4, tier on | 57.6 ms, 156 | −12.6 [−22.3, −3.4], 162 | −14.6 [−22.0, −7.4], 158 | −0.9 [−8.8, +7.0], 146 | −4.2 [−12.7, +4.0], 148 | +7.2 [+1.5, +13.3], 132 |
| Sep 5, tier on | 46.3 ms, 120 | −1.0 [−1.5, −0.5], 126 | −0.8 [−1.3, −0.3], 124 | −2.0 [−2.6, −1.3], 138 | −0.8 [−1.4, −0.2], 122 | −0.2 [−0.8, +0.4], 106 |

- **A timeout only evicts earlier.** No TTL arm turned an LRU miss into a hit
  in any run. TTLs add 2–6 misses and hold 3–6% less GPU KV, but trail LRU.
- **Adaptive vs fixed.** At the same coverage, per-tool timeouts lose fewer
  returns (2–4 extra misses instead of 6), but the latency difference is
  smaller than either interval.
- **Mean-duration fails without a tier.** It loses 17% on Sep 5 (20 extra
  misses) once a miss means a recompute.
- **Known returns** save 8.0% (Sep 4) and 9.1% (Sep 5) without the tier.
- **Sep 4, tier on, is timing noise.** The TTL losses there come almost
  entirely from returns where the TTL arm and LRU did identical work. The
  path-change part is −2.0 ms (fixed) and −0.1 ms (adaptive);
  `sep04_tier_on/path_decomposition/` has the split.
- Completion time to the 32nd token follows TTFT. Requests run one at a time,
  so goodput is not measured.

## Files and commands

```bash
for day in sep04 sep05; do for tier in on off; do
  sbatch --export=ALL,DAY=$day,TIER=$tier experiments/live_policy_adaptive_ttl/job.sh
done; done
python -m experiments.live_policy_adaptive_ttl.summarize      # writes summary.json
```

`run.sh` takes the frozen cohorts from earlier local runs
(`--frozen-workload-from`). Without that flag the runner rebuilds the same
cohorts from the trace. Reports are in `sep0{4,5}_tier_{on,off}/`, and all
numbers above are in `summary.json`.
