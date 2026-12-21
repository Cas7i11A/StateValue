# Oracle return labels (CPU tier on)

How much could the horizon-forecast rule (`statevalue`) gain from perfect knowledge of its
target, whether the next return arrives within the 10 s horizon? The oracle
arms keep the score, cost curve, size divisor and allocator, and only replace
the fitted probability:

- `statevalue_oracle` sets p = 1 if the next request arrives within the horizon
  on the logical replay clock, else 0. It is also 0 after a session's last
  replayed request.
- `statevalue_oracle_no_end` uses the label only while a later request exists,
  and the fitted forecast after the last one.
- `statevalue_oracle_eps{10,20,30}` flip the no-end labels with probability ε.
  The flips are nested and identical in both arm orders.

Setup for all runs: Qwen2.5-1.5B, 256 MiB GPU KV and a 4 GiB LMCache tier.
Each run has three held-out cohorts of 16 sessions (two returns each) and both
arm orders. Policy decisions use a logical clock; TTFT is wall time.
Intervals are 95% bootstrap intervals over the 192 matched returns.

## Results

**Perfect labels, Sep 5** (`sep05_full/`, 864 measured requests):

| Policy | Mean return TTFT | CPU restores (of 192) | Restored tokens |
|---|---:|---:|---:|
| LRU | 53.50 ms | 120 | 374,176 |
| Horizon forecast (fitted) | 54.86 ms | 122 | 381,024 |
| Horizon forecast, true labels | 51.27 ms | 98 | 295,488 |

**Without session-end knowledge** (`mainline_sep04/`, `mainline_sep05/`).
Difference vs LRU per matched return:

| Day | Horizon forecast (fitted) | Oracle | Oracle, no session end |
|---|---:|---:|---:|
| Sep 4 (LRU 50.33 ms) | −0.14 ms (−1.22, +0.86) | −1.08 ms (−2.27, +0.07) | −1.36 ms (−2.49, −0.31) |
| Sep 5 (LRU 49.60 ms) | −1.38 ms (−4.82, +0.79) | −2.15 ms (−5.55, −0.01) | −2.12 ms (−5.45, +0.01) |

The gain survives without session-end knowledge, so it comes from
within-session return timing.

**Noisy labels, Sep 5** (`noise_sep05/`, `noise_sep05_rep2/`, pooled in
`core_figure/`). AUC is the ranking AUC of each arm's probability at
reconstructed eviction decisions (`scripts/probability_auc.py`).

| Return probability | AUC | Restores avoided vs LRU | TTFT saved vs LRU, both runs pooled |
|---|---:|---:|---:|
| Oracle, ε = 0 | 1.00 | 14 | +0.30 ms (−1.53, +1.61) |
| ε = 0.1 | 0.91 | 12 | +1.02 ms (+0.28, +1.76) |
| ε = 0.2 | 0.77 | 14 | +1.27 ms (+0.60, +1.94) |
| ε = 0.3 | 0.66 | 4 | +0.24 ms (−0.46, +0.91) |
| Horizon forecast (fitted) | 0.72 | −2 | −0.06 ms (−0.78, +0.63) |

Placement is deterministic: both runs give the same misses and the same
miss→hit and hit→miss flips for every arm. Labels with AUC ≥ 0.77 avoid as
many restores as perfect ones. The fitted table (AUC 0.72) avoids none, so its
errors are not random flips. One return of 328.5 ms in the replicate widens
the ε = 0 interval.

## Where the latency difference comes from

`scripts/path_decomposition.py` splits each paired saving into returns whose
cache path changed and returns whose path did not
(`path_decomposition/`). With the CPU tier, LRU's miss penalty is 9.9–16.1 ms
over a 41–43 ms GPU hit. A policy changes the path of only 32–42 of 192
returns, so placement is worth at most about 1–1.5 ms. Returns whose path did
not change differ by −1.15 to +1.71 ms between arms, timing noise as large as
the effect. `../live_policy_recompute/` repeats the test without the tier.

## Reproduce

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
python scripts/live_policy_interleaved.py --output runs/live-policy/oracle-sep05 \
  --plan runs/plans/native-lru-probe-v2.json \
  --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
  --costs experiments/recovery_cost_profile/results.json \
  --heldout-trace $trace/2026-09-05.jsonl.zst \
  --calibration-exclude $trace/2026-08-30.jsonl.zst \
  --evaluation-exclude $trace/2026-09-0{1,2,3,4}.jsonl.zst \
  --policies lru statevalue statevalue_oracle --gpu-bytes 268435456 \
  --policy-clock logical --arm-order counterbalanced --seeds 42 43 44
python -m statevalue.profiling.live_interleaved --run runs/live-policy/oracle-sep05 \
  --output runs/live-policy/oracle-sep05/report     # needs Matplotlib
```

The other runs change `--policies` (for example `statevalue_oracle_no_end`
or `statevalue_oracle_eps20`) and the held-out day.
