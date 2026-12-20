| Run | Policy | Misses LRU → policy | Miss→hit | Hit→miss | Path-change saving (ms) | Same-path difference (ms) | Total saving (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sep 5 rep2, recompute | statevalue | 120 → 124 | 14 | 18 | -0.51 | +0.71 | +0.20 |
| Sep 5 rep2, recompute | statevalue_oracle_eps20 | 120 → 130 | 12 | 22 | -1.80 | -0.77 | -2.57 |
| Sep 5 rep2, recompute | statevalue_oracle_eps30 | 120 → 134 | 10 | 24 | -1.88 | -1.43 | -3.30 |
| Sep 5 rep2, recompute | statevalue_oracle_no_end | 120 → 114 | 20 | 14 | +3.75 | +3.35 | +7.10 |
| Sep 5, recompute | statevalue | 120 → 124 | 14 | 18 | -0.13 | +1.04 | +0.91 |
| Sep 5, recompute | statevalue_oracle_eps20 | 120 → 130 | 12 | 22 | -1.17 | -0.33 | -1.51 |
| Sep 5, recompute | statevalue_oracle_eps30 | 120 → 134 | 10 | 24 | -1.03 | -1.28 | -2.31 |
| Sep 5, recompute | statevalue_oracle_no_end | 120 → 114 | 20 | 14 | +3.52 | +3.23 | +6.75 |
| Sep 5, CPU tier | statevalue | 120 → 122 | 14 | 16 | -0.39 | -0.45 | -0.84 |
| Sep 5, CPU tier | statevalue_oracle_eps10 | 120 → 108 | 26 | 14 | +0.15 | +0.55 | +0.70 |
| Sep 5, CPU tier | statevalue_oracle_eps20 | 120 → 106 | 26 | 12 | +0.37 | +0.74 | +1.11 |
| Sep 5, CPU tier | statevalue_oracle_eps30 | 120 → 116 | 22 | 18 | -0.18 | +0.18 | +0.01 |
| Sep 5, CPU tier | statevalue_oracle_no_end | 120 → 106 | 26 | 12 | +0.56 | +0.28 | +0.84 |
| Sep 5 rep2, CPU tier | statevalue | 120 → 122 | 14 | 16 | -0.23 | +0.96 | +0.73 |
| Sep 5 rep2, CPU tier | statevalue_oracle_eps10 | 120 → 108 | 26 | 14 | +0.42 | +0.93 | +1.34 |
| Sep 5 rep2, CPU tier | statevalue_oracle_eps20 | 120 → 106 | 26 | 12 | +0.93 | +0.50 | +1.43 |
| Sep 5 rep2, CPU tier | statevalue_oracle_eps30 | 120 → 116 | 22 | 18 | +0.51 | -0.04 | +0.47 |
| Sep 5 rep2, CPU tier | statevalue_oracle_no_end | 120 → 106 | 26 | 12 | +0.78 | -1.02 | -0.23 |

| Run | LRU GPU-hit mean (ms) | LRU miss mean (ms) | Miss penalty (ms) |
|---|---:|---:|---:|
| Sep 5 rep2, recompute | 31.0 | 103.9 | 72.9 |
| Sep 5, recompute | 47.2 | 109.0 | 61.8 |
| Sep 5, CPU tier | 42.1 | 52.0 | 9.9 |
| Sep 5 rep2, CPU tier | 41.3 | 53.8 | 12.4 |
