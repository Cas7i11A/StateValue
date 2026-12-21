# Whole tool-chain replay: LRU, horizon forecast and StateValue (the central result)

Names: in code, `statevalue_seq` is StateValue as described in the paper, `statevalue` is the
horizon-forecast baseline (the same score with P(return within 10 s)), and `belady` is the
next-request oracle.

The final live test. Earlier replays stopped each session after three requests
(a prime and two returns). One request in three was therefore a session's
last, while only 0.2% of tool-call responses end a session in the calibration
trace (57 of 27,650). Any calibrated forecast expects those contexts back, and
LRU frees their space by ageing them out. This replay keeps the same sessions,
contexts and arrival offsets but replays every request of each tool chain
(`--steps-per-session 0`). 85% of chains end the way they do in the trace,
with a response that calls no tool.

## Policies

- `lru`: vLLM's native block order.
- `statevalue`: the horizon-forecast baseline, P(return within 10 s | tool, time waited) ×
  recovery saving per MiB.
- `statevalue_seq`: the same hook and value per MiB, with the return estimate
  from `statevalue/policies/sequence_model.py`. The model is fitted on Aug 30
  using every adjacent request pair and treats session ends as "never
  returns". It adds two online signals:
  - Whether the last response called a tool. Within 10 s, 13% of replies
    without a tool call are followed by a request, against 83% after a tool
    call.
  - The session's previous gap. Consecutive log gaps correlate at 0.43.

  The score is E[exp(−R/τ)] × saving/MiB with τ = 2 s, chosen on development
  cohorts.

## Offline screen (exact block replay, `../policy_iteration`)

Development cohorts: 58 cohorts, 17,926 returns. The figures are the change in
estimated TTFT vs LRU. In parentheses: cohorts better / worse than LRU.

| Policy | Tier on (LRU 25.8 ms) | Tier off (LRU 58.0 ms) |
|---|---|---|
| Next-request oracle | −3.85% (58/0) | −19.7% (58/0) |
| `statevalue_seq` | −1.98% (58/0) | −10.5% (58/0) |
| `statevalue` | −0.45% (36/22) | −4.3% (46/12) |
| LRU, replies without a tool call evicted first | −0.37% (55/0) | −2.3% (58/0) |

Ablation, tier on / off: dropping session pace costs the most (−1.32% /
−7.4%). Dropping the no-tool-reply signal costs less (−1.55% / −8.5%), and
dropping tool types costs least (−1.70% / −9.1%).

The test cohorts (Sep 4–5, cohorts 42–44) were screened before the live run:

| Policy | Tier on | Tier off |
|---|---|---|
| `statevalue_seq` | −2.49%, misses 887 → 743 | −12.3% |
| `statevalue` | −1.55%, misses 781 | −3.7% |
| Next-request oracle | −4.23% | −19.7% |

## Live results

Sep 4 and Sep 5, cohorts 42–44. Two counterbalanced rounds per cohort, after
one excluded warm-up round. Qwen2.5-1.5B, 256 MiB GPU KV, CPU tier of 4 GiB or
off. `validate_sim` reproduces every allocation and GPU hit of all trials, and
each arm's live misses equal twice the simulated ones.

| Mean TTFT after a tool call | Sep 4, tier off | Sep 5, tier off | Both days | Paired rounds faster |
|---|---:|---:|---:|---:|
| LRU | 64.8 ms | 48.0 ms | 55.0 ms | |
| `statevalue` | −2.3% | −2.5% | −2.4% (53.7 ms) | 10/12 |
| `statevalue_seq` | **−10.1%** | **−7.8%** | **−8.9%** (50.1 ms) | 12/12 |

Without the tier, the live gains are 73% of the offline estimate on both days
(−13.9% and −10.7% predicted). Each path costs what the recovery profile says.
On Sep 4 the sequence model turns 176 of LRU's recomputes into full or partial
GPU hits.

With the tier on, misses fall as predicted (LRU 918 / 856, `statevalue`
822 / 740, `statevalue_seq` 752 / 734 on Sep 4 / Sep 5). TTFT is confounded,
though. A request often waits hundreds of engine steps before its first step
while the LMCache lookup completes: the median is 54 steps, the p99 1,951, at
about 0.33 ms per step. This also happens on full GPU hits and its size varies
between runs. It is not CPU starvation: with 12 CPUs it persists, and the
LMCache server used about 4% of one CPU (`cpu_sampler.py`). Tier-on TTFT
(Sep 4: LRU 103.9 ms; Sep 5: 84.5 ms) is therefore not reported as a policy
effect.

## Files and commands

- `sep0{4,5}_tier_{on,off}/`: reports (`results.json`, per-request CSVs,
  `validation.json`).
- `job.sh` / `run.sh`: one Slurm job per day and tier; the commands are in the
  header of `job.sh`. Raw runs are archived as
  `runs/live-policy/chains-*-verified.tar.gz`.
- `central_result.py [--check]`: regenerates the paper's live table (per-day and pooled change,
  session-bootstrap interval, paired replays faster, recovery paths, tier-on misses) from the
  reports; `--tier-off DIR DIR [--tier-on DIR DIR]` reads a rerun instead.
- `summarize.py REPORT_DIR ...`: compares a report with the offline prediction.
