# Policy iteration with an exact block replay

Tools for screening eviction policies offline, then confirming the best on GPU.

* `statevalue/simulation/blocks.py` replays the live vLLM 0.30 prefix cache
  block by block: the free-queue order, tail-first release, the null block,
  LMCache's split restore allocation, and the scored policies' persistent
  re-sort. `validate_sim.py` compares it with live raw runs. On the six live
  runs below, all 168 trials match in every allocation's victims and every
  request's GPU hit tokens (tier on and off; LRU, StateValue, tail fix, oracle,
  no-end oracle, noisy oracles).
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

Raw inputs and screen outputs live in `runs/sim/` (not tracked).

## Findings

Three-request replay, development cohorts (58 cohorts, 1,856 returns):

| Policy | Tier on | Tier off |
|---|---|---|
| Belady | −6.8% | −27.1% |
| True return times, not session ends | −4.8% | −21.7% |
| Session ends known, model timing | −3.6% | −15.9% |
| Best realistic forecast | −0.7% | −4.6% |
| StateValue | +0.0% | −2.4% |

Knowing which sessions ended is worth most of the headroom, and in this replay
it is an artifact: one request in three is a session's last because the replay
stops after three, against 0.2% of tool-call responses in the calibration
trace. The whole-chain replay removes that artifact; see
`experiments/live_policy_chains/README.md` for its screen and live test.
