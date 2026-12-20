# Whole tool-chain replay: LRU, StateValue, and StateValue with a sequence model

Status: design fixed before the live run. September 4 and 5 results below.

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

## Live results: September 4 (cohorts 42–44, two rounds each, 1,858 returns per arm)

Reports: `sep04_tier_on/`, `sep04_tier_off/`; raw runs archived as
`runs/live-policy/chains-sep04_tier_{on,off}-20261219-230147-verified.tar.gz`.
Comparison with the prediction: `python experiments/live_policy_chains/summarize.py sep04_tier_on sep04_tier_off`.

**Placement matched the prediction exactly.** `validate_sim` reproduces every
allocation and every GPU hit of all 42 trials (both tier settings, warm-up
included), and each arm's live misses equal twice the simulated ones.

| Mean return TTFT | Tier on: live | vs LRU (predicted) | Misses | Tier off: live | vs LRU (predicted) | Misses |
|---|---|---|---|---|---|---|
| LRU | 103.9 ms | | 918 | 64.8 ms | | 918 |
| StateValue | 85.1 ms | −18.1% (−1.5%) | 822 | 63.3 ms | −2.3% (−4.2%) | 888 |
| StateValue, sequence model | 87.4 ms | −15.9% (−3.2%) | 752 | 58.2 ms | **−10.1%** (−13.9%) | 798 |

Paired cohort rounds faster than LRU: tier on, StateValue 6/6 and sequence
model 5/6; tier off, StateValue 4/6 and sequence model 6/6.

**Tier off behaves as predicted**, with about three quarters of the
estimated gain: each path costs what the profile says (full GPU hit 32–33 ms,
partial recompute 62–69 ms, full recompute 106–108 ms), and the sequence model
turns 176 of LRU's recomputes into hits or partial hits.

**Tier on does not.** LRU's mean is 104 ms, against 26 ms expected from the
recovery profile, and the gaps between arms are several times the predicted
ones. Almost all of it is time the request waits in the engine before its
first step: TTFT correlates 0.98 with `steps_to_first_token`, which is 2 for
every request with the tier off but has median 54, p90 712 and p99 1,951 with
it (about 0.33 ms per step). The stall is heavier on CPU restores (mean 351
steps) than on full GPU hits (mean 104), and declines over a trial. The
three-request replays had the same stall but milder (median 72, p99 111 on
Sep 4). The mechanism is not yet identified (candidates: the LMCache
connector's asynchronous lookup and load, or blocks held by pending
write-through stores). Because full GPU hits also stall (mean 78 ms under LRU,
69–70 ms under the other arms), the tier-on differences between arms are not
all due to the misses they avoid. Tier-on TTFT from this run should not be
read as the policies' effect until the stall is explained.

## Live results: September 5 (cohorts 42–44, 2,604 returns per arm)

Reports: `sep05_tier_on/`, `sep05_tier_off/`; raw runs
`runs/live-policy/chains-sep05_tier_{on-20261220-010945,off-20261220-024737}-verified.tar.gz`.
The tier-on job ran with 12 CPUs instead of 4 (changed while queued, to test CPU starvation as the
stall's cause); tier off kept 4. `validate_sim` again matches every allocation and GPU hit, and live
misses equal twice the simulated ones in every arm.

| Mean return TTFT | Tier on: live | vs LRU (predicted) | Misses | Tier off: live | vs LRU (predicted) | Misses |
|---|---|---|---|---|---|---|
| LRU | 84.5 ms | | 856 | 48.1 ms | | 856 |
| StateValue | 59.2 ms | −30.0% (−1.6%) | 740 | 46.8 ms | −2.5% (−3.3%) | 856 |
| StateValue, sequence model | 71.7 ms | −15.2% (−2.0%) | 734 | 44.3 ms | **−7.8%** (−10.7%) | 764 |

Paired cohort rounds faster than LRU: tier off, StateValue 6/6 and sequence model 6/6; tier on,
StateValue 6/6 and sequence model 2/6.

**Both days, tier off** (4,462 returns per arm): LRU 55.0 ms, StateValue 53.7 ms (−2.4%, 10/12
paired rounds faster), sequence model 50.1 ms (**−8.9%, 12/12**). Live gains are 73% of the offline
estimate on both days (Sep 4 −10.1 vs −13.9%; Sep 5 −7.8 vs −10.7%).

**Tier on is still confounded.** With 12 CPUs the stall persists: steps before the first token have
median 53, p90 604, p99 1,544 (34% of returns above 100 steps), and during the run the LMCache server
used about 4% of one CPU while the driver's polling loop used one core. CPU starvation within the job
is therefore not the cause. The arms' ranking flips between days (StateValue ahead of the sequence
model on Sep 5, behind it in the prediction), and restore TTFT differs between arms with the same
path (median 106 ms under LRU, 47 ms under StateValue). Tier-on TTFT from these runs is not reported
as a policy effect; their misses are.
