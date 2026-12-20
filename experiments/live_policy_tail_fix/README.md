# Tail-fix control: long waits no longer look likely to return

## Question

Does the fitted StateValue lose to LRU partly because of how its return
table treats long waits? Beyond the last landmark age (120 s), `predict`
returns the pooled base rate (0.84 for the August 30 table). A session that
has been idle for minutes, including one that has already ended, then looks
more likely to return than one idle for 30 s, so the policy keeps it on GPU.

An offline check on the September 5 decision points (the same reconstruction
as `live_policy_oracle/noise_auc_sep05.json`, 1,427 decisions) found:

| Ranking | AUC |
| --- | ---: |
| Fitted table, original tail | 0.7235 |
| Fitted table, tail fix | 0.7548 |
| Idle time alone (recency) | 0.8088 |

46 decisions hit the 0.84 fallback; 45 of them scored a session after its
final request, and none returned within 10 s.

## Change

`statevalue_tail_fix` is `statevalue` with one difference: `predict(...,
tail="last")` uses the latest supported landmark at or below the elapsed
time instead of the base rate. The default (`tail="constant"`) is unchanged
and gives the same probabilities as before.

## Replay

September 5 frozen cohorts (seeds 42–44,
`runs/live-policy/marginal-window256-sep05-20261210-111135-a1`), LRU,
StateValue and StateValue with the tail fix, counterbalanced orders, 256 MiB
GPU KV, run once with the 4 GiB LMCache tier (`sep05_tier_on`) and once
without (`sep05_tier_off`).

```bash
sbatch experiments/live_policy_tail_fix/job.sh   # from the repository root
```

## Reading the result

If the tail fix closes the gap to LRU, the long-wait fallback explains part
of the loss. If it still trails LRU, the remaining gap comes from the table
ranking worse than recency even within short waits (offline AUC 0.67 versus
0.75 for waits under 10 s).
