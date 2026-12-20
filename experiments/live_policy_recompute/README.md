# Recompute fallback: does the oracle's gain scale with the miss penalty?

Status: **prediction written 2026-12-10, before any run.** Nothing in this
directory has been run yet.

## Why this experiment

With the common 4 GiB LMCache tier, a return whose prefix is not on GPU pays a
CPU restore of about 10–16 ms over a GPU hit (LRU arm, four September 4/5
runs). Even oracle return labels change the cache path of only 32–42 of 192
returns, so the latency saving is capped near 1 ms. That is the same size as
the timing noise on returns whose cache path does not change
(`../live_policy_oracle/path_decomposition/`).

Without a CPU tier, an evicted prefix must be recomputed. The recovery profile
(`../recovery_cost_profile/results.json`, median TTFT minus GPU reuse) gives:

| Prefix tokens | CPU restore penalty | Recompute penalty | Ratio |
| ---: | ---: | ---: | ---: |
| 512 | 4.4 ms | 10.9 ms | 2.5× |
| 1,024 | 6.2 ms | 24.0 ms | 3.9× |
| 2,048 | 8.2 ms | 59.0 ms | 7.2× |
| 4,096 | 13.8 ms | 140.6 ms | 10.2× |

September 5 prefixes have median 3,912 tokens (range 672–4,096).

## Principle under test

Latency saved vs. LRU ≈ (returns moved from miss to hit − returns moved from
hit to miss) × penalty per miss ÷ returns. If this holds, raising the penalty
per miss should raise the saving from the same kind of placement change.

## Predictions (written before running)

Setup: same frozen September 5 cohorts as `noise_sep05`, same return model,
cost profile, 256 MiB GPU KV, logical clock, three cohorts, both orders. Arms:
`lru`, `statevalue`, `statevalue_oracle_no_end`, `statevalue_oracle_eps20`,
`statevalue_oracle_eps30`. `--cpu-cache none`. Scores use the recompute
penalty, since no context has a confirmed CPU copy.

1. The oracle (ε = 0) has fewer prefix misses than LRU.
2. The oracle's mean saving per miss→hit return is at least 3× its value with
   the CPU tier (CPU tier: 6–12 ms per return across the four runs).
3. The oracle's total saving vs. LRU is positive with a 95% request-level
   interval that excludes zero, and larger than the same-path difference in
   magnitude.
4. Ordering by label quality is kept: ε = 0 ≥ ε = 0.2 > ε = 0.3 in misses avoided.

Prediction 2 or 3 failing counts against the principle. The fitted
StateValue is reported as measured, with no prediction made for it.

Caveat known in advance: the recompute fallback changes the scores (recompute
cost grows faster than size), so placement can differ from the CPU-tier runs.
The comparison is between the two configurations' per-return savings and
totals, not a claim that the same returns flip.

## Run

From the repository root, either `sbatch experiments/live_policy_recompute/job.sh`
or, inside an A6000 session, `bash experiments/live_policy_recompute/job.sh`.
`job.sh` fetches and verifies the pinned model (`environment/fetch_model.py`,
about 4 minutes) and a Matplotlib environment on node-local storage, then calls
`run.sh`. Raw output stays on the node and is archived as one tarball under
`runs/live-policy/`, since a raw run writes over a thousand files and the home
file system has a file-count quota. Expected GPU time is about 30 minutes, longer
than the CPU-tier runs because recompute TTFT is up to about 160 ms.
`RUN_NAME` (default `sep05`) names the report directory; `run.sh` refuses to
overwrite an existing one.

## Results (Slurm job 14353388, Dec 10 2026)

Raw run: `runs/live-policy/recompute-sep05-20261210-172141-verified.tar.gz`.
Report: `sep05/` (validation passed: 1,680 requests, zero preemptions, exact
token accounting, no CPU restores; `functional_checks_passed` is false only
because this run has no TTL or mean-duration arm to check). Per-path split:
`path_decomposition/`. Intervals: 95% request-level bootstrap over the 192
matched returns (5,000 draws, seed 0), computed by `tier()` in
`presentation/poster/make_figures.py` and stored in
`presentation/poster/figures_data.json`. CPU-tier comparison: `noise_sep05`.

| Return TTFT saved vs. LRU (ms) | CPU tier on | CPU tier off |
|---|---:|---:|
| LRU miss penalty (miss mean − hit mean) | 9.9 | 61.8 |
| Known returns (ε = 0) | +0.84 [−0.17, +1.82] | +6.75 [+2.97, +10.80] |
| ε = 0.2 | +1.11 [+0.22, +2.00] | −1.51 [−5.68, +2.75] |
| ε = 0.3 | +0.01 [−1.03, +1.01] | −2.31 [−6.51, +1.94] |
| Fitted StateValue | −0.84 [−1.84, +0.16] | +0.91 [−2.27, +4.28] |

With the tier off, LRU's mean return TTFT is 85.8 ms, so known returns save
7.9%; the saving is positive in all three cohorts (+4.6, +7.2, +8.5 ms).

1. Holds. Known returns: 114 misses vs. LRU's 120 (20 miss→hit, 14 hit→miss).
2. Holds. Saving per miss→hit return: 51.2 ms, 7.4× the 6.9 ms in `noise_sep05`.
3. Holds. Total +6.75 ms, interval [+2.97, +10.80]; the same-path difference is
   +3.23 ms, smaller than the total.
4. Holds. Misses avoided: ε = 0: 6, ε = 0.2: −10, ε = 0.3: −14.

Not predicted: about half the known-return saving (+3.23 of +6.75 ms) comes from
returns whose path does not change. Without a CPU tier a miss is partial, and the
known-return policy recomputes 12.6% fewer prefix tokens (327,200 vs. 374,176).
Noisy labels, harmless with the tier, lose to LRU without it. A second CPU-tier
replicate (`noise_sep05_rep2`) gave −0.23 ms for known returns, so the CPU-tier
figure is itself within noise; this no-tier run has one replicate.

## Repeat (written before running, Dec 10 2026)

`sbatch --export=ALL,RUN_NAME=sep05_rep2 experiments/live_policy_recompute/job.sh`
reruns the identical configuration into `sep05_rep2/`, as `noise_sep05_rep2`
did for the CPU tier; `path_decomposition/` is then rebuilt over both no-tier
runs and both CPU-tier runs. Predictions 1–4 above are checked again on the
repeat alone, with the same thresholds. Added for the repeat:

5. Known returns save more than 3 ms per return with the tier off in both runs,
   against under 1 ms in each CPU-tier run (+0.84, −0.23).

If the repeat fails 2, 3 or 5, the poster reports both runs and the storage-tier
claim is weakened to what both support.

## Repeat results (Slurm job 14353960, node ins087; first run on ins092)

Raw run: `runs/live-policy/recompute-sep05_rep2-20261210-180803-verified.tar.gz`;
report `sep05_rep2/` (validation passed, 1,680 requests, zero preemptions).
The logical clock makes cache decisions identical across runs (same misses and
path changes), so the repeat tests timing on another node, not other workloads.
LRU's mean return TTFT was 76.6 ms here against 85.8 ms on ins092.

| Return TTFT saved vs. LRU (ms) | Run 1 | Repeat | Pooled, 95% CI |
|---|---:|---:|---:|
| LRU miss penalty | 61.8 | 72.9 | |
| Known returns (ε = 0) | +6.75 | +7.10 [+2.85, +11.69] | +6.92 [+4.00, +9.83], 8.5% |
| ε = 0.2 | −1.51 | −2.57 | −2.04 [−5.15, +1.05] |
| ε = 0.3 | −2.31 | −3.30 | −2.81 [−5.94, +0.30] |
| Fitted StateValue | +0.91 | +0.20 | +0.55 [−2.01, +3.00] |

Pooled CPU-tier runs (`noise_sep05`, `noise_sep05_rep2`) for comparison: known
returns +0.30 [−1.53, +1.61]; miss penalty 9.9 and 12.4 ms.

1–4 hold on the repeat alone: 114 vs. 120 misses; 61.0 ms saved per miss→hit
return (6.9 and 9.7 ms with the tier); total +7.10 ms with an interval above
zero, same-path part +3.35 ms; misses avoided 6, −10, −14. 5 holds: +6.75 and
+7.10 ms with the tier off, +0.84 and −0.23 ms with it on. Known returns are
positive in all six cohorts (+4.6, +7.2, +8.5; +5.3, +8.7, +7.2). The poster
reports the pooled values (`tier()` in `presentation/poster/make_figures.py`).
