# Adaptive TTL: does a per-tool timeout close the gap to known returns?

Status: design and predictions written 2026-12-10 before any run; results added after all four runs (jobs 14354519–14354522).

## Why this experiment

The course question asks for LRU, fixed and adaptive TTL, and cost-aware
caching. Earlier live runs compared LRU, a fixed 10 s TTL, Mean-duration and
StateValue, but not an adaptive TTL. A fixed TTL treats every tool the same.
An adaptive TTL tests whether setting a separate timeout for each tool is
enough, without ranking prefixes by recovery value.

## Adaptive TTL baseline

Each idle prefix expires when its idle time reaches the TTL of the tool it is
waiting on. That TTL is the per-tool quantile q of completed gaps in the
August 30 calibration file. Expiry uses the same mechanism as the fixed TTL:
before each lookup, zero-reference blocks of expired prefixes are invalidated.
Capacity eviction otherwise stays native LRU.

**Quantile.** q = 0.839, the share of August 30 gaps shorter than 10 s. The
fixed 10 s TTL and the adaptive TTL therefore cover the same share of
calibration returns (84%). They differ only in how the timeout is split
across tools. The pooled quantile is exactly 10.0 s.

Tools with fewer than 20 gaps or 3 sessions use the pooled TTL. This is the
same rule as Mean-duration (38 tools have their own TTL).

| Tool | Adaptive TTL | Mean wait (Mean-duration) |
|---|---:|---:|
| Read | 3.7 s | 7.7 s |
| Edit | 3.8 s | 19.2 s |
| *Search | 5.5 s | 30.3 s |
| *File Ops | 10.9 s | 22.4 s |
| *Interpreter | 13.7 s | 34.8 s |
| *Network | 16.2 s | 12.9 s |
| Other | 18.9 s | 56.6 s |
| *Build/Test | 21.6 s | 32.2 s |
| *Wait/Poll | 61.0 s | 63.1 s |
| Ask User | 332.1 s | 343.1 s |
| Subagent | 479.2 s | 300.2 s |
| pooled fallback | 10.0 s | 29.5 s |

**Offline check of the frozen cohorts, before any run.** These counts compare
each source return gap with its TTL, over 96 source returns per day:

| Day | Fixed TTL | Adaptive TTL | Both |
|---|---:|---:|---:|
| Sep 4 | 14 | 9 | 8 |
| Sep 5 | 18 | 18 | 17 |

This counts only expiry. Capacity eviction under the 256 MiB budget decides
most misses.

**Code changes**

- `statevalue/policies/baselines.py`: `fit_adaptive_ttls`, `coverage_quantile`, `adaptive_ttl_s`.
- `statevalue/cache/live_priority.py`: `ttl_for`; expiry for both TTL policies.
- `statevalue/demos/live_interleaved.py`: `--adaptive-ttl-trace` and `--adaptive-ttl-quantile`.
  - A held-out replay must fit on its `--calibration-exclude` file.
  - The fitted table is stored in `config.json` under `adaptive_ttls`.
- The run lock is now per Slurm job, so runs on different GPUs can proceed in parallel.
- Tests: `tests/test_adaptive_ttl.py` and a new case in `tests/test_live_priority.py`.
- The replay simulator is unchanged and does not offer `adaptive_ttl`.

## Runs

There are four runs, one Slurm job each: September 4 and September 5, each
with the CPU tier on and off. Every run uses the same frozen cohorts as earlier
runs on that day:

- Sep 5: `runs/live-policy/marginal-window256-sep05-20261210-111135-a1`.
- Sep 4: `runs/live-policy/heldout-four-01`.

Each run has six arms: LRU, Fixed TTL (10 s), Adaptive TTL, Mean-duration,
StateValue and Known returns (`statevalue_oracle_no_end`). Each run uses three
cohorts and both orders, with a logical clock, 256 MiB of GPU KV, and the
4 GiB LMCache tier on or off.

```bash
for day in sep04 sep05; do for tier in on off; do
  sbatch --export=ALL,DAY=$day,TIER=$tier experiments/live_policy_adaptive_ttl/job.sh
done; done
python -m experiments.live_policy_adaptive_ttl.summarize   # after all four finish
```

`summarize.py` was written before the runs. For each run it reports:

- the paired return-TTFT saving against LRU, with a 95% bootstrap interval (5,000 draws, seed 0);
- misses and miss-to-hit / hit-to-miss transitions;
- the GPU blocks the TTL expired.

Secondary metrics were added to `summarize.py` after the jobs were submitted
but before any result arrived. They carry no predictions:

- **Completion time:** paired return latency through the 32nd output token, with a bootstrap interval.
- **Memory:** mean and peak GPU KV held by cached prefixes after each measured request, and peak CPU residency.
- **Transfer:** CPU restore and store tokens, and prefill tokens computed.
- **Harness requests/s:** requests run serially, one at a time, including harness overhead. This is not goodput, and goodput is not measured.

## Predictions (written before running)

0. **Reproducibility.** Arms already run on the same cohorts reproduce their
   earlier miss counts exactly, because cache decisions are deterministic
   under the logical clock.
   - Sep 5 with the tier off: LRU 120, StateValue 124 and Known returns 114 of 192.
   - Sep 4 with the tier on: LRU 156, Fixed TTL 162, Mean-duration 146 and StateValue 148 CPU restores.
1. **Tier off.** On both days, Known returns has a larger pooled saving than
   either TTL arm.
2. **Tier off.** On both days, neither TTL arm's 95% interval lies entirely
   above zero, so neither beats LRU.
3. **Sep 4.** With each tier setting, Adaptive TTL has fewer misses than
   Fixed TTL. Offline, 9 against 14 source returns outlive their TTL.
4. **Tier off is worse for TTL arms.** For each TTL arm and day, the saving
   against LRU is lower with the tier off than with it on. Expiry mostly
   turns hits into misses, and a miss costs a recompute (about 60–70 ms)
   instead of a restore (about 10 ms).

A failed prediction is reported as failed.

## Results (jobs 14354519–14354522)

All four runs passed validation:

- 1,728 measured requests each;
- zero preemptions;
- exact token accounting;
- verified CPU logs where the tier is on.

Raw data is in `runs/live-policy/adaptive-ttl-*-verified.tar.gz`. `summary.json` holds every number below.
Return TTFT saved against LRU in the same run, with 95% bootstrap intervals (positive = faster). Misses are out of 192 returns.

| Run | LRU | Fixed TTL | Adaptive TTL | Mean-duration | StateValue | Known returns |
|---|---:|---:|---:|---:|---:|---:|
| Sep 4, tier off | 89.9 ms, 156 | −4.1 [−6.9, −1.7], 162 | −2.4 [−4.2, −1.1], 158 | +0.5 [−3.7, +4.6], 154 | +0.7 [−3.5, +4.9], 154 | **+7.2 [+3.4, +11.3]**, 148 |
| Sep 5, tier off | 76.8 ms, 120 | −5.2 [−8.3, −2.5], 126 | −5.3 [−8.4, −2.5], 124 | −13.0 [−17.9, −8.2], 140 | +0.6 [−3.0, +4.5], 124 | **+7.0 [+2.7, +11.5]**, 114 |
| Sep 4, tier on | 57.6 ms, 156 | −12.6 [−22.3, −3.4], 162 | −14.6 [−22.0, −7.4], 158 | −0.9 [−8.8, +7.0], 146 | −4.2 [−12.7, +4.0], 148 | +7.2 [+1.5, +13.3], 132 |
| Sep 5, tier on | 46.3 ms, 120 | −1.0 [−1.5, −0.5], 126 | −0.8 [−1.3, −0.3], 124 | −2.0 [−2.6, −1.3], 138 | −0.8 [−1.4, −0.2], 122 | −0.2 [−0.8, +0.4], 106 |

**Predictions**

0. **Holds.**
   - Sep 5 with the tier off: LRU 120, StateValue 124 and Known returns 114, as before.
   - Sep 4 with the tier on: LRU 156, Fixed TTL 162, Mean-duration 146 and StateValue 148, as before.
1. **Holds.** With the tier off, Known returns saves +7.2 and +7.0 ms. The TTL arms are at −4.1 / −2.4 ms (Sep 4) and −5.2 / −5.3 ms (Sep 5).
2. **Holds.** With the tier off, both TTL intervals lie entirely *below* zero on both days, so both TTLs are slower than LRU.
3. **Holds.** On Sep 4, Adaptive TTL has 158 misses against Fixed TTL's 162 with either tier setting. On Sep 5 it is 124 against 126.
4. **Fails on Sep 4, holds on Sep 5.**
   - Sep 5: the TTL arms lose more with the tier off (−5.2 / −5.3 ms) than on (−1.0 / −0.8 ms).
   - Sep 4: they lose more with the tier on (−12.6 / −14.6 ms) than off (−4.1 / −2.4 ms).
   - The Sep 4 tier-on loss is almost entirely on returns where the TTL arm and LRU did identical work: the same misses and the same GPU tokens.
   - There, block means (seed × order) differ by −38 to +46 ms with signs that flip. The tier-off runs stay within 0–2.5 ms, and the earlier `../live_policy_heldout_four` run shows −6 to +27 ms.
   - The policy-attributable part (path changes, `sep04_tier_on/path_decomposition/`) is −2.0 ms (Fixed TTL) and −0.1 ms (Adaptive TTL) with the tier on. With the tier off it is −3.2 and −1.1 ms, which is the predicted direction.
   - This is an explanation found after the fact. The prediction as written fails.

**What else the runs show**

- **A timeout only evicts earlier.** No TTL arm turned an LRU miss into a hit in any run (miss-to-hit = 0, four runs, both TTLs). A TTL can only add misses (2–6 per run) while freeing GPU KV early:
  - mean GPU KV held is 2.6–3.3% lower on Sep 4 and 5.7–6.3% lower on Sep 5;
  - every other arm fills the 256 MiB budget.
- **Adaptive against fixed.** At the same calibration coverage (84%), per-tool timeouts lose fewer returns (2 or 4 misses instead of 6). Their latency still trails LRU, and differs from the fixed TTL by less than either interval's width.
- **Known returns replicate.** With the tier off, Known returns saves 8.0% (Sep 4) and 9.1% (Sep 5). The two earlier Sep 5 recompute runs gave +6.75 and +7.10 ms.
- **Mean-duration fails without a tier.** It loses 17% on Sep 5 (20 extra misses) once a miss means a recompute.
- **Completion time** to the 32nd token follows TTFT. Known returns finish +11.7 ms [+7.4, +16.2] sooner on Sep 4 and +3.1 ms [−1.7, +8.2] on Sep 5 (tier off). The TTL arms finish 2.9–10.7 ms later.
- **Goodput is not measured.** Requests run one at a time.
