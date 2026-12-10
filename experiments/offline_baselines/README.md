# Offline policy comparison

## Question and scope

Does StateValue reduce estimated recovery cost relative to simulated prefix LRU at matched capacities? This is an independent-prefix simulator, not native vLLM block LRU or a live latency/goodput measurement.

## Frozen setup

Raw run: `runs/offline-policy/baselines-02`. Source/code hashes, source-disjoint folds, frozen requests and fitted fold models are preserved there.

5 source-session folds; arrival-layout seeds [42, 43, 44]; fixed prefix lengths [512, 1024, 2048, 4096]. Session starts are aligned into 10s; within-session waits and active intervals are unchanged. Each eligible segment gets an independent fixed prefix. Histories are only earlier completed same-session command-template gaps.

GPU budgets are fixed before policy execution, starting at the maximum active footprint across layouts/folds. The final budget holds all contexts and eliminates capacity evictions. Fixed TTL still expires idle prefixes. CPU budgets are enforced with CPU LRU. The current incoming prefix and all active prefixes are protected. Final contexts are not removed using future knowledge.

## Primary: common CPU admission

All policies write through to the CPU tier at idle completion, when a prefix fits. GPU eviction preserves an existing CPU copy, or discards if none remains. With zero control overhead and measured restoration cheaper than recomputation, policy differences concern GPU victim order and TTL expiry. CPU-write cost is excluded, so this compares recovery costs only.

Across 30 matched budget/layout settings, StateValue improves in 0, worsens in 18, and ties in 12. These settings are correlated; counts are descriptive, not independent trials or statistical significance.

| CPU MiB | GPU MiB | LRU recovery ms/return | StateValue ms/return | Saving % (mean over layouts) |
|---:|---:|---:|---:|---:|
| 0 | 336 | 19.057 | 19.290 | -1.22 |
| 0 | 420 | 19.054 | 19.255 | -1.05 |
| 0 | 504 | 19.054 | 19.072 | -0.09 |
| 0 | 672 | 19.054 | 19.054 | +0.00 |
| 0 | 2408 | 19.054 | 19.054 | +0.00 |
| 4096 | 336 | 19.056 | 19.108 | -0.28 |
| 4096 | 420 | 19.054 | 19.088 | -0.18 |
| 4096 | 504 | 19.054 | 19.069 | -0.08 |
| 4096 | 672 | 19.054 | 19.054 | +0.00 |
| 4096 | 2408 | 19.054 | 19.054 | +0.00 |

Positive saving favors StateValue. Negative settings are retained. `comparison.csv` also reports return-path rates and eviction counts.

At the tightest feasible GPU capacity, 336 MiB, LRU's average return GPU-hit rate is 99.973%. This workload has very little headroom for better recovery decisions. Eviction counts alone do not imply pressure on states that actually return. The result is a boundary case: better held-out probability scores do not automatically improve placement. It does not establish performance on workloads with many simultaneously waiting agents.

## Fresh offload: assumed-cost sensitivity

Write rates [0.0] ms/MiB are explicit unmeasured assumptions; zero is an optimistic bound. Both start with no CPU copies and use the same CPU LRU and budgets. LRU always spills a GPU victim if it fits the CPU tier. StateValue can discard when the write and estimated CPU replacement cost exceed expected recovery savings. This comparison changes both GPU victim ordering and offload admission. It is not a pure victim-order ablation.

The sensitivity metric includes all requests, compulsory misses, charged writes and configured control costs. The primary metric excludes compulsory first accesses and measures return recovery only. Never mix these two denominators.

## Interpretation limits

- Small retrospective source-session cross-validation, not chronological/user-held-out validation or a new independent dataset.
- Prefix sizes, independence and session overlap are constructed; original prompts, shared blocks and context growth are not replayed.
- Recovery values are A6000 path TTFT medians with a 16-token suffix and 32 output tokens; CPU writes are not measured by that profile.
- Active durations and the arrival timeline are fixed. Modeled costs do not delay requests; queueing, transfer bandwidth, interference and goodput are not simulated.
- A fixed-horizon greedy value score can lose to LRU; no optimality or superiority is assumed.
- Arrival-layout ranges are sensitivity ranges, not confidence intervals. Repeated layouts reuse the same source sessions.

## Artifacts

`results.json`, `comparison.csv`, `paired.csv`, and PNG/PDF/SVG figures. Raw events, per-fold metrics, models and complete runtime snapshots are under the recorded raw run. See the simulation section of the policy guide for reproduction.

## Added baselines

Fixed TTL expires idle GPU entries after 10 seconds, checked before request
lookup. Capacity evictions within the window follow LRU. Mean duration uses the
estimated recovery savings per MiB-second of GPU occupancy, with mean waiting
times fitted on each fold's training sessions only.

Across the 30 matched write-through settings (two CPU budgets, five GPU
capacities, three arrival layouts), compared with simulated LRU:

| Policy | Better | Tied | Worse |
|---|---:|---:|---:|
| Fixed TTL | 0 | 0 | 30 |
| Mean duration | 0 | 10 | 20 |
| StateValue | 0 | 12 | 18 |

These results are estimated recovery costs for this trace replay. The capacity
control still allows TTL expiry. See `paired.csv` and `policy_comparison.pdf`
for the results across policies and budgets.
