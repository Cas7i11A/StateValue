# Oracle return-time control

This experiment asks how much the original StateValue eviction rule can
gain from perfect knowledge of its target, whether the next return will
arrive within the prediction horizon. It compares native block LRU,
original StateValue with the frozen fitted probabilities, and the same
StateValue score with an oracle label in place of the probability.

The oracle gives a context probability one when that context's next
observed request occurs within the fitted model's horizon on the logical
replay clock. Otherwise the probability is zero, including after the
context's final replayed request. The latter uses knowledge of replay
termination and is part of the diagnostic. Both StateValue arms use
the same recovery cost curve, size divisor and stable sort. All three
arms share the event sequence, active block protection and CPU
admission. The oracle uses future
events to rank blocks in this replay and evaluates one fixed policy rule.
Its results quantify the effect of perfect horizon labels in that rule.
The score still treats all returns inside the horizon alike, and the
oracle's cheaper lookup can also change policy time.

The main result is `sep05_full/`: the September 5 held-out workload with
48 sessions and 96 observed waits across three disjoint cohorts (seeds
42–44), 864 measured and 144 warmup requests. The earlier `sep05/` and
`sep03/` directories each contain only the first cohort (seed 42, 288
measured requests), run after LMCache lock timeouts. Two later attempts
at three September 3 cohorts also ended with lock timeouts, so the
September 3 result remains one cohort. Each cohort
runs the three policies in two opposing orders. The A6000 runtime uses
the pinned Qwen2.5-1.5B FP16
checkpoint, 256 MiB GPU KV and a common 4 GiB LMCache tier. The paired
comparisons use a logical clock for policy decisions and wall time for
TTFT. Both dates use the same frozen inputs for scoring and exclude
calibration session IDs. The September 5 workload also excludes the
September 3 and 4 source sessions.

## Results: September 5, three cohorts

| Policy | Mean return TTFT (ms) | Median (ms) | Pooled p95 (ms) | CPU restores (of 192) | Restored tokens | Decision (ms/request) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LRU | 53.50 | 53.74 | 67.95 | 120 | 374,176 | 0.00 |
| StateValue (fitted) | 54.86 | 54.63 | 67.61 | 122 | 381,024 | 0.91 |
| StateValue (oracle) | 51.27 | 51.47 | 68.90 | 98 | 295,488 | 0.64 |

The oracle reordered 198 of 796 scored allocations. Against LRU, 32
returns moved from CPU restoration to a full GPU hit and 10 moved the
other way, a net 22 fewer restores and 21% fewer restored tokens. Mean
TTFT favored the oracle in five of six ordered comparisons, with
savings from −2.55 to +5.58 ms. The fitted StateValue favored LRU in
two of six. Pooled p95 did not improve. All 1,008 requests passed token
accounting and CPU log checks with zero preemptions.

With perfect horizon labels, the unchanged scoring and eviction rule
lowers mean return TTFT by about 4% relative to LRU on this held-out
workload. The fitted probabilities do not reach that, so on this workload
the gap is in prediction rather than in the eviction rule. This is one
date and three cohorts; September 3 could not be confirmed at the same
scale.

Raw runs: `runs/live-policy/oracle-full-sep05-20261210-verified.tar.gz`
(succeeded) and `runs/live-policy/oracle-full-sep03-20261210-failed.tar.gz`
(two September 3 lock timeouts).

## Results: oracle without session-end knowledge, September 4 and 5

`statevalue_oracle_no_end` uses the oracle label while a later request
exists in the session and the fitted forecast after the final replayed
request. Each date: three cohorts, both orders, 1,152 measured requests,
all checks passed. Differences are per matched return, policy minus LRU
(bootstrap over requests, which treats requests as independent).

| Date | Policy | Mean return TTFT (ms) | p95 (ms) | CPU restores (of 192) | Δ vs LRU (ms, 95% CI) | Cohorts faster than LRU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sep 4 | LRU | 50.33 | 60.02 | 156 | — | — |
| Sep 4 | StateValue (fitted) | 50.19 | 61.94 | 148 | −0.14 (−1.22, +0.86) | 2 of 3 |
| Sep 4 | Oracle | 49.25 | 62.32 | 122 | −1.08 (−2.27, +0.07) | 2 of 3 |
| Sep 4 | Oracle, no session end | 48.97 | 59.50 | 132 | −1.36 (−2.49, −0.31) | 3 of 3 (one at −0.02) |
| Sep 5 | LRU | 49.60 | 60.64 | 120 | — | — |
| Sep 5 | StateValue (fitted) | 48.22 | 59.26 | 122 | −1.38 (−4.82, +0.79) | 3 of 3 |
| Sep 5 | Oracle | 47.44 | 59.61 | 98 | −2.15 (−5.55, −0.01) | 3 of 3 |
| Sep 5 | Oracle, no session end | 47.47 | 60.60 | 106 | −2.12 (−5.45, +0.01) | 3 of 3 |

Removing session-end knowledge does not remove the oracle's gain, so the
gain comes from within-session return timing. The Sep 5 oracle gain
repeats the earlier `sep05_full` run (−2.23 ms). The fitted StateValue
does not: it was +1.36 ms against LRU in `sep05_full` and −1.38 ms here,
and on Sep 4 it was 6.0% slower than LRU in `heldout-four-01` but ties
here. Absolute latencies drift by up to about 26 ms between runs of the
same workload, so only within-run paired differences are comparable.

Raw runs: `runs/live-policy/oracle-mainline-sep04-20261210-verified.tar.gz`
and `runs/live-policy/oracle-mainline-sep05-20261210-verified.tar.gz`.

## Dose-response: noisy oracle labels, September 5

`statevalue_oracle_eps{10,20,30}` flip the no-end oracle's labels with
probability ε. One uniform draw per request (seed, session, position) is
shared by all ε, so flips are nested and identical in both policy orders.
After a session's final request every arm uses the fitted forecast, as in
`statevalue_oracle_no_end` (ε = 0). The x axis is the offline ranking AUC of
each arm's probability at reconstructed decision points (each request time,
every other idle session; `scripts/probability_auc.py`,
`noise_auc_sep05.json`). The fitted table's AUC is measured the same way.

One run (`noise_sep05/`), three cohorts, both orders, 1,728 measured
requests, all checks passed.

| Return probability | AUC | Restores avoided vs LRU (of 192) | TTFT saved vs LRU (ms, 95% CI over requests) |
| --- | ---: | ---: | ---: |
| Oracle, ε = 0 | 1.00 | 14 | +0.84 (−0.17, +1.82) |
| ε = 0.1 | 0.91 | 12 | +0.70 (−0.38, +1.72) |
| ε = 0.2 | 0.77 | 14 | +1.11 (+0.22, +2.00) |
| ε = 0.3 | 0.66 | 4 | +0.01 (−1.03, +1.01) |
| Fitted StateValue | 0.72 | −2 | −0.84 (−1.84, +0.16) |

Placement shows a threshold: noisy labels with AUC ≥ 0.77 avoid 12–14
restores, about the same as perfect labels, while AUC 0.66 avoids 4. The
fitted table has AUC 0.72 yet avoids none (−2), fewer than the ε = 0.3
labels with lower AUC. Its errors are not random flips, so AUC alone does
not place it on the curve. Latency follows placement in direction but the
effects are about 1 ms and most request-level intervals include zero.
The ε = 0 saving here (+0.84 ms) is smaller than in the two earlier
September 5 runs of the same workload (+2.12 and +2.23 ms for the oracle
arms).

Figure: `core_figure/core_figure.{pdf,png,svg}` from
`scripts/core_figure.py`; data in `core_figure/core_figure_data.json`.
Raw run: `runs/live-policy/oracle-noise-sep05-20261210-verified.tar.gz`.

### Replication (`noise_sep05_rep2/`)

A second full run of the same six arms passed all checks (1,728 measured
requests). Placement reproduced exactly: every arm has the same miss count
and the same miss→hit and hit→miss flips as the first run. Pooled over both
runs (`core_figure/`), TTFT saved vs. LRU with 95% request-level intervals:

| Return probability | AUC | Restores avoided (both runs) | Pooled TTFT saved (ms) |
| --- | ---: | ---: | ---: |
| Oracle, ε = 0 | 1.00 | 14, 14 | +0.30 (−1.53, +1.61) |
| ε = 0.1 | 0.91 | 12, 12 | +1.02 (+0.28, +1.76) |
| ε = 0.2 | 0.77 | 14, 14 | +1.27 (+0.60, +1.94) |
| ε = 0.3 | 0.66 | 4, 4 | +0.24 (−0.46, +0.91) |
| Fitted StateValue | 0.72 | −2, −2 | −0.06 (−0.78, +0.63) |

The ε = 0 interval is wide because of one return in the replication with
TTFT 328.5 ms (57.6 ms for the same request under LRU). No other return in
either run exceeds 150 ms. That single stall lowers the ε = 0 mean of that
run by about 1.4 ms. It is kept in all numbers above. Its path-change part
in the replication is +0.78 ms.

## Where the latency difference comes from

`scripts/path_decomposition.py` splits each paired saving vs. LRU into
returns whose cache path changed (miss→hit or hit→miss, where a miss is any
return whose prefix is not fully on GPU) and returns whose path did not
change. The two parts sum exactly to the total. Output:
`path_decomposition/path_decomposition.{md,csv,json}`.

- Placement is deterministic. The same policy on the same September 5
  cohorts gives identical miss counts and flips in every run: fitted
  StateValue 14 miss→hit and 16 hit→miss in three runs, the oracle 32/10 in
  two, the no-end oracle 26/12 in two.
- Every oracle arm with AUC ≥ 0.77 has a positive path-change saving
  (+0.15 to +1.49 ms). The fitted StateValue's path-change part is negative
  in three of four runs (−0.21 to −0.39 ms) and +0.19 ms in the fourth.
- Returns whose path did not change differ by −1.15 to +1.71 ms between arms
  in the same run. That timing noise is as large as the placement effect and
  explains why total savings for the same arm vary between runs (fitted
  StateValue −1.36, +1.38, −0.84 ms on September 5).
- LRU's miss penalty with the CPU tier is 9.9–16.1 ms over a 41–43 ms GPU hit.
  With 32–42 path changes out of 192 returns, the placement effect is bounded
  near 1–1.5 ms in this configuration. `../live_policy_recompute/` tests
  whether a larger miss penalty scales it.

## Reproduce

Use the [CUDA 12.9 environment](../../docs/environment.md) with the
pinned model in the Hugging Face cache and the [frozen trace and
calibration artifacts](../../docs/final-evaluation.md).

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
stamp=$(date +%Y%m%d-%H%M%S)

for day in 03 05; do
  excluded=("$trace"/2026-09-0{1,2}.jsonl.zst)
  seeds=(42)
  if [ "$day" = 05 ]; then
    excluded+=("$trace"/2026-09-0{3,4}.jsonl.zst)
    seeds+=(43 44)
  fi
  run="runs/live-policy/oracle-sep$day-$stamp"
  python scripts/live_policy_interleaved.py --output "$run" \
    --plan runs/plans/native-lru-probe-v2.json \
    --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
    --costs experiments/recovery_cost_profile/results.json \
    --heldout-trace "$trace/2026-09-$day.jsonl.zst" \
    --calibration-exclude "$trace/2026-08-30.jsonl.zst" \
    --evaluation-exclude "${excluded[@]}" \
    --policies lru statevalue statevalue_oracle --gpu-bytes 268435456 \
    --policy-clock logical --arm-order counterbalanced \
    --seeds "${seeds[@]}" > "$run.log" 2>&1
  # Use a Python environment with Matplotlib for reporting.
  python3 -m statevalue.profiling.live_interleaved --run "$run" --output "$run/report"
done
```

To skip reconstructing the sessions, pass `--frozen-workload-from`
with the matching earlier trace-built replay directory. The runner
verifies the saved workload digest, the probe plan hash and the
original trace hashes before taking the requested prefix of cohorts.
