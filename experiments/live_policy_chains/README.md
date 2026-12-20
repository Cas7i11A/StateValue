# Whole tool-chain replay: LRU, StateValue, and StateValue with a sequence model

Status: design fixed before the live run. Results are added below once the run finishes.

## Why a new replay

The earlier live replays take the first three requests of one tool chain per
session (a prime and two returns) and then stop. One request in three is
therefore a session's last, while in the calibration trace only 57 of 27,650
responses with a tool call (0.2%) end their session. After such a cut the last
response usually still holds a tool call, so any calibrated forecast expects
that context back within seconds. In the replay it never comes back, and those
contexts take GPU space that LRU frees simply by ageing them out.

The offline screen (exact block replay, `experiments/policy_iteration`) shows
how much this matters on the development days (Sep 1–3, and Sep 4 cohorts 45
and up). Without the CPU tier:

| Knowledge | Change vs LRU |
|---|---|
| Belady (true next request of every session) | −27.1% |
| True return times, but not which sessions ended | −21.7% |
| Which sessions ended, model timing | −15.9% |
| Best realistic forecast | −4.6% |

Knowing which sessions ended is worth more than anything a forecast can know.
In the three-request replay that knowledge is an artifact of the cut, not a
property of agents.

This replay keeps the same sessions, contexts, arrival offsets and first three
requests, but replays every request of each tool chain
(`--steps-per-session 0`). A chain is cut early only where a later step no
longer shares the replayed prefix (6–9 chains per day). 85% of chains end the
way chains end in the trace: with a response that calls no tool.

## Policies

* `lru`: vLLM's native block order.
* `statevalue`: the original policy (landmark table, P(return within 10 s), times
  recovery saving per MiB).
* `statevalue_seq`: the same allocator hook and the same value per MiB, but the
  return estimate comes from `statevalue.policies.sequence_model`. That model is
  fitted on the same calibration day (Aug 30), with every adjacent request pair
  instead of only completed gaps after tool calls. It adds two signals the
  server observes online:
  * whether the last response called a tool at all. Over the calibration day a
    response without tool calls is followed by a request within 10 s 13% of the
    time (median gap 87 s), against 83% after a tool call;
  * the session's previous completed gap. Consecutive log gaps correlate at 0.43;
    after a gap under 1 s the next is within 5 s 86% of the time, after a gap of
    10–30 s 41%.

  It also treats elapsed time as continuous and counts session ends as
  "never returns". The score is E[exp(−R/τ)] × saving/MiB, where R is the
  remaining wait and τ = 2 s (chosen on development cohorts; see below).

No policy uses the request count, the replay's session length or any oracle field.

## Development screen (offline, whole chains)

Exact block replay of 58 development cohorts (17,926 returns). Latency is
estimated from the recovery profile; a CPU-tier miss pays the full restore
premium, since partial and zero-hit restores cost about the same live.
"Better/worse" counts cohorts against LRU.

| Policy | Tier on (LRU 25.80 ms) | Tier off (LRU 58.00 ms) |
|---|---|---|
| Belady (upper bound) | −3.85% (58/0) | −19.7% (58/0) |
| Sequence model, τ = 2 s, value per MiB (chosen) | −1.98% (58/0) | −10.5% (58/0) |
| Sequence model, τ = 10 s | −1.80% (57/1) | −9.8% (58/0) |
| Sequence model, P(return within 2 s) | −1.87% (58/0) | −9.9% (58/0) |
| StateValue | −0.45% (36/22) | −4.3% (46/12) |
| LRU, but a reply without tool calls is evicted first | −0.37% (55/0) | −2.3% (58/0) |
| StateValue with oracle returns (P within 10 s) | −1.29% (50/8) | −6.2% (52/6) |

τ between 1 and 5 s with either value exponent (0 or 1) lands within 0.15
points of each other with the tier and within 0.55 points without it;
τ = 2 s with value per MiB is best in both tier settings. The live
controller's code path (`live_statevalue_seq` in the screen) reproduces the
screened policy exactly.

Which signal carries the gain (same development cohorts; the chosen form with
signals removed, `screen.py dev --chains --set ablations`):

| Variant | Tier on | Tier off |
|---|---|---|
| All signals (chosen) | −1.98% | −10.5% |
| Without tool types | −1.70% | −9.1% |
| Without the reply-without-tools signal | −1.55% | −8.5% |
| Without session pace | −1.32% | −7.4% |
| Session pace only | −1.32% | −7.3% |
| Reply-without-tools signal only | −0.78% | −3.9% |
| Continuous elapsed time and value per MiB only | −0.41% | −2.2% |

Pace contributes most, then the reply signal, then tool types; each removal
costs something and all three together are best.

## Offline prediction for the test cohorts (recorded before the live run)

Same screen, policy form fixed above. The September 4 and 5 cohorts 42–44 are
the ones the live run replays; September 5 cohorts 45 and up were never used
by any run.

| Cohorts | Policy | Tier on | Tier off |
|---|---|---|---|
| Sep 4–5, 42–44 (6 cohorts, 2,231 returns) | StateValue, sequence model | −2.49% (6/0), misses 887 → 743 | −12.3% (6/0) |
| | StateValue | −1.55% (5/1), misses 781 | −3.7% (6/0) |
| | Belady | −4.23% | −19.7% |
| Sep 5, 45–56 (12 cohorts, 4,384 returns) | StateValue, sequence model | −1.80% (12/0), misses 1,543 → 1,324 | −9.3% (12/0) |
| | StateValue | −0.12% (7/5) | −0.6% (6/6) |
| | Belady | −3.60% | −18.3% |

Placement is exact, so the live miss counts of each arm should equal twice
these (two rounds per cohort). TTFT is the open question: the estimate uses the
recovery profile's median path costs, and live overheads differ from them.

## Protocol

* Form chosen on development cohorts only (offline screen,
  `screen.py dev --chains`).
* Test: September 4 and 5, cohorts 42–44, the cohorts of every earlier live
  replay; both tier settings; counterbalanced arm order, two rounds per cohort,
  one excluded warm-up round, as before.
* The block replay reproduces every live allocation of the earlier runs, so the
  offline prediction for these exact cohorts is recorded before the run, and
  `validate_sim` checks the live allocations afterwards.

Run: one job per day and tier setting; the commands are in the header of `job.sh`.
