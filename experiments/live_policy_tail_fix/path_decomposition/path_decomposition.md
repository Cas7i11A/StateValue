| Run | Policy | Misses LRU → policy | Miss→hit | Hit→miss | Path-change saving (ms) | Same-path difference (ms) | Total saving (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sep 5 tail-fix, CPU tier | statevalue | 120 → 122 | 14 | 16 | -0.63 | -0.99 | -1.62 |
| Sep 5 tail-fix, CPU tier | statevalue_tail_fix | 120 → 122 | 14 | 16 | -2.49 | -4.19 | -6.68 |
| Sep 5 tail-fix, recompute | statevalue | 120 → 124 | 14 | 18 | -0.22 | +0.72 | +0.50 |
| Sep 5 tail-fix, recompute | statevalue_tail_fix | 120 → 124 | 14 | 18 | -0.29 | +0.68 | +0.39 |
| Sep 5, CPU tier (Dec 10) | statevalue | 120 → 122 | 14 | 16 | -0.39 | -0.45 | -0.84 |
| Sep 5, CPU tier (Dec 10) | statevalue_oracle_eps10 | 120 → 108 | 26 | 14 | +0.15 | +0.55 | +0.70 |
| Sep 5, CPU tier (Dec 10) | statevalue_oracle_eps20 | 120 → 106 | 26 | 12 | +0.37 | +0.74 | +1.11 |
| Sep 5, CPU tier (Dec 10) | statevalue_oracle_eps30 | 120 → 116 | 22 | 18 | -0.18 | +0.18 | +0.01 |
| Sep 5, CPU tier (Dec 10) | statevalue_oracle_no_end | 120 → 106 | 26 | 12 | +0.56 | +0.28 | +0.84 |
| Sep 5, recompute (Dec 10) | statevalue | 120 → 124 | 14 | 18 | -0.13 | +1.04 | +0.91 |
| Sep 5, recompute (Dec 10) | statevalue_oracle_eps20 | 120 → 130 | 12 | 22 | -1.17 | -0.33 | -1.51 |
| Sep 5, recompute (Dec 10) | statevalue_oracle_eps30 | 120 → 134 | 10 | 24 | -1.03 | -1.28 | -2.31 |
| Sep 5, recompute (Dec 10) | statevalue_oracle_no_end | 120 → 114 | 20 | 14 | +3.52 | +3.23 | +6.75 |

| Run | LRU GPU-hit mean (ms) | LRU miss mean (ms) | Miss penalty (ms) |
|---|---:|---:|---:|
| Sep 5 tail-fix, CPU tier | 89.3 | 116.6 | 27.4 |
| Sep 5 tail-fix, recompute | 30.4 | 103.8 | 73.3 |
| Sep 5, CPU tier (Dec 10) | 42.1 | 52.0 | 9.9 |
| Sep 5, recompute (Dec 10) | 47.2 | 109.0 | 61.8 |
