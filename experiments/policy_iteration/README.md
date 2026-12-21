# Policy iteration with an exact block replay

Names: in code, `statevalue_seq` is StateValue as described in the paper, `statevalue` is the
horizon-forecast baseline (the same score with P(return within 10 s)), and `belady` is the
next-request oracle.

Tools for screening eviction policies offline, then confirming the best on GPU.

* `statevalue/simulation/blocks.py` replays the live vLLM 0.30 prefix cache
  block by block: the free-queue order, tail-first release, the null block,
  LMCache's split restore allocation, and the scored policies' persistent
  re-sort. `validate_sim.py` compares it with live raw runs: all 168 trials of
  six three-request runs (tier on and off; LRU, horizon forecast, oracle and noisy
  oracle arms) and every trial of the four whole-chain runs match in every
  allocation's victims and every request's GPU hit tokens.
* `statevalue/simulation/block_policies.py` reproduces each live policy's
  score and the per-request fields the runner sets.
* `make_cohorts.py` builds every 16-session cohort a trace day allows, with
  the live runner's rules (`--full-chains` replays whole tool chains). The
  first three cohorts of a day are the standard replays, byte for byte.
* `dump_sequences.py` caches calibration request sequences for the
  sequence model (`statevalue/policies/sequence_model.py`).
* `policies.py` holds candidate and oracle scorers. `screen.py` replays every
  cohort of a split under each candidate in both tier settings, and estimates
  return TTFT from the recovery profile.

Splits: `dev` is Sep 1–3 plus Sep 4 cohorts 45 and up; `test_std` is Sep 4–5
cohorts 42–44 (the live cohorts); `test_fresh` is Sep 5 cohorts 45 and up.

Raw inputs (cohorts, sequence dumps) live in `runs/sim/` (not tracked); set `STATEVALUE_SIM_DIR` to
use another directory. The screen outputs behind every reported number are committed in
[`results/`](results/) (`extra/` holds the baselines, calibration-day and 14B screens). From the
repository root, on a CPU node:

```bash
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
python -m experiments.policy_iteration.make_cohorts --full-chains runs/sim 2026-09-0{1,2,3,4,5}
python -m experiments.policy_iteration.dump_sequences runs/sim/seq-2026-08-30.json $trace/2026-08-30.jsonl.zst
python -m experiments.policy_iteration.screen runs/sim/screen-chain-dev.json dev --chains
python -m experiments.policy_iteration.validate_sim RUN_DIR      # a raw live run
sbatch experiments/policy_iteration/extra_job.sh                 # baselines, calibration days, 14B
```

## Findings

Three-request replay, development cohorts (58 cohorts, 1,856 returns):

| Policy | Tier on | Tier off |
|---|---|---|
| Next-request oracle | −6.8% | −27.1% |
| True return times, not session ends | −4.8% | −21.7% |
| Session ends known, model timing | −3.6% | −15.9% |
| Best realistic forecast | −0.7% | −4.6% |
| Horizon forecast | +0.0% | −2.4% |

Knowing which sessions ended is worth most of the headroom, and in this replay
it is an artifact: one request in three is a session's last because the replay
stops after three, against 0.2% of tool-call responses in the calibration
trace. The whole-chain replay removes that artifact; see
`experiments/live_policy_chains/README.md` for its screen and live test.

The policy chosen on whole chains (`statevalue_seq`: sequence model, discounted
return with τ = 2 s, value per MiB) also helps on the three-request replay, but
less, since a forecast cannot know where the replay cuts a chain:

| Three-request replay | Tier on | Tier off |
|---|---|---|
| Development (58 cohorts), `statevalue_seq` | −0.62% (34/22) | −4.1% (42/16) |
| Development, horizon forecast | +0.01% (29/29) | −2.4% (37/21) |
| Sep 4–5 cohorts 42–44 (the earlier live cohorts), `statevalue_seq` | −1.8% (4/2), misses 138 → 127 | −7.3% (6/0) |
| Same cohorts, horizon forecast | +0.5% (3/3), misses 135 | −1.2% (4/2) |

(Counts in parentheses: cohorts better/worse than LRU. Estimated TTFT per return
from the recovery profile, as in `screen.py`.)

## GPU KV capacity (whole chains, development cohorts)

`screen.py dev --chains --gpu-mib N --only lru,statevalue,live_statevalue_seq,belady`
(outputs `screen-chain-dev-{128,512,1024}mib.json`, copied to `results/`; 256 MiB is the
main screen above). Change in estimated TTFT per return vs LRU, all 58 cohorts
pooled; LRU misses in the first column.

| GPU KV | LRU misses | Tier on: oracle / StateValue / horizon forecast | Tier off: oracle / StateValue / horizon forecast |
|---|---|---|---|
| 128 MiB | 10,115 | −0.06% / −0.02% / +0.03% | −3.2% / −1.7% / −0.6% |
| 256 MiB | 6,601 | −3.85% / −1.98% / −0.45% | −19.7% / −10.5% / −4.3% |
| 512 MiB | 3,060 | −3.89% / −1.93% / −0.17% | −21.7% / −10.9% / −0.5% |
| 1,024 MiB | 649 | −1.22% / −0.72% / +0.43% | −9.7% / −6.4% / +2.2% |

At 128 MiB nearly every return misses under any order, so retention has little
to choose; at 1 GiB few do. The sequence model keeps a third to two thirds of the oracle's
headroom at every size (at 1 GiB, 55/2 cohorts better with the tier, 58/0
without), while the horizon forecast falls behind LRU at 1 GiB.

## Model-free baselines, calibration day, and a 14B projection

`sbatch experiments/policy_iteration/extra_job.sh` (whole chains, 256 MiB unless noted; outputs and
`SUMMARY.txt` in `runs/sim/extra/`, copied to `results/extra/`). New scores in `policies.py`: `lru2` (LRU-K with K = 2),
`lfu`, `pace_rule` (no fitted parameters: remaining wait = previous gap minus time waited, as long
again as already waited once overdue, never for a reply without tool calls) and `pace_rule_value`
(the same wait discounted with τ = 2 s, times value per MiB). Change in estimated TTFT vs LRU:

| Policy | Dev on | Dev off | test_std on | test_std off | test_fresh on | test_fresh off |
|---|---|---|---|---|---|---|
| StateValue (`statevalue_seq`) | −1.98% | −10.5% | −2.49% | −12.3% | −1.80% | −9.3% |
| Pace rule | −1.43% | −8.4% | −1.38% | −8.8% | −1.50% | −8.0% |
| Pace rule × value per MiB | −1.48% | −8.3% | −1.77% | −8.1% | −1.84% | −7.8% |
| LRU-2 | −1.20% | −5.7% | −1.62% | −7.5% | −1.15% | −5.1% |
| Horizon forecast | −0.45% | −4.3% | −1.55% | −3.7% | −0.12% | −0.6% |
| LRU, no-tool replies first | −0.37% | −2.3% | −0.46% | −2.8% | −0.37% | −2.5% |
| LFU | +1.35% | +4.1% | +1.18% | +3.3% | +2.33% | +7.0% |

A rule with no fitted parameters that uses the same two signals (session pace and whether the last
reply called a tool) already gets about 80% of the sequence model's gain without the CPU tier; the
fitted model adds 1.3–3.5 points and is best in every column except test_fresh with the tier, where
the pace rule × value ties it (−1.84 vs −1.80%). LRU-2, the classic policy that sees the previous
gap implicitly, gets about half to 60%. LFU is worse than LRU.

**Calibration day.** The sequence model refitted on one other day, tested on all 18 Sep 4–5 test
cohorts (which exclude every session seen on Sep 1–4): Aug 30 −2.04% / −10.4%, Sep 1 −2.05% / −10.0%,
Sep 2 −2.09% / −10.3%, Sep 3 −1.90% / −9.8% (tier on / off), better than LRU on 18/18 cohorts in
every case.

**14B projection.** The Qwen2.5-14B recovery profile at the same token capacity (1,755 MiB = 585
blocks, so placement is the same up to the scores' use of costs):

| Split | Tier | LRU | StateValue | Horizon forecast | Oracle |
|---|---|---|---|---|---|
| Dev | on | 73.8 ms | −2.15% | −0.54% | −4.24% |
| Dev | off | 357.1 ms | −13.7% | −5.8% | −26.0% |
| test_std | on | 74.4 ms | −2.73% | −1.75% | −4.70% |
| test_std | off | 352.9 ms | −16.7% | −6.0% | −26.2% |
| test_fresh | on | 72.1 ms | −1.89% | −0.00% | −3.98% |
| test_fresh | off | 309.0 ms | −12.7% | −1.1% | −25.1% |

Without the tier the sequence model would save about 49 ms per return on 14B (dev), against 6 ms
on 1.5B; with the tier about 1.6 ms against 0.5 ms. The relative gain without the tier grows from
10.5% to 13.7% because recompute grows faster with model size than reuse does. These are
projections from measured path costs, not replays.
