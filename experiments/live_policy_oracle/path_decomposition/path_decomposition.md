| Run | Policy | Misses LRU → policy | Miss→hit | Hit→miss | Path-change saving (ms) | Same-path difference (ms) | Total saving (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sep 5 (full) | statevalue | 120 → 122 | 14 | 16 | -0.21 | -1.15 | -1.36 |
| Sep 5 (full) | statevalue_oracle | 120 → 98 | 32 | 10 | +1.25 | +0.98 | +2.23 |
| Sep 5 (mainline) | statevalue | 120 → 122 | 14 | 16 | -0.34 | +1.71 | +1.38 |
| Sep 5 (mainline) | statevalue_oracle | 120 → 98 | 32 | 10 | +0.73 | +1.43 | +2.15 |
| Sep 5 (mainline) | statevalue_oracle_no_end | 120 → 106 | 26 | 12 | +0.49 | +1.63 | +2.12 |
| Sep 5 (noise) | statevalue | 120 → 122 | 14 | 16 | -0.39 | -0.45 | -0.84 |
| Sep 5 (noise) | statevalue_oracle_eps10 | 120 → 108 | 26 | 14 | +0.15 | +0.55 | +0.70 |
| Sep 5 (noise) | statevalue_oracle_eps20 | 120 → 106 | 26 | 12 | +0.37 | +0.74 | +1.11 |
| Sep 5 (noise) | statevalue_oracle_eps30 | 120 → 116 | 22 | 18 | -0.18 | +0.18 | +0.01 |
| Sep 5 (noise) | statevalue_oracle_no_end | 120 → 106 | 26 | 12 | +0.56 | +0.28 | +0.84 |
| Sep 5 (noise rep2) | statevalue | 120 → 122 | 14 | 16 | -0.23 | +0.96 | +0.73 |
| Sep 5 (noise rep2) | statevalue_oracle_eps10 | 120 → 108 | 26 | 14 | +0.42 | +0.93 | +1.34 |
| Sep 5 (noise rep2) | statevalue_oracle_eps20 | 120 → 106 | 26 | 12 | +0.93 | +0.50 | +1.43 |
| Sep 5 (noise rep2) | statevalue_oracle_eps30 | 120 → 116 | 22 | 18 | +0.51 | -0.04 | +0.47 |
| Sep 5 (noise rep2) | statevalue_oracle_no_end | 120 → 106 | 26 | 12 | +0.78 | -1.02 | -0.23 |
| Sep 4 (mainline) | statevalue | 156 → 148 | 16 | 8 | +0.19 | -0.05 | +0.14 |
| Sep 4 (mainline) | statevalue_oracle | 156 → 122 | 36 | 2 | +1.49 | -0.41 | +1.08 |
| Sep 4 (mainline) | statevalue_oracle_no_end | 156 → 132 | 28 | 4 | +0.90 | +0.47 | +1.36 |

| Run | LRU GPU-hit mean (ms) | LRU miss mean (ms) | Miss penalty (ms) |
|---|---:|---:|---:|
| Sep 5 (full) | 43.4 | 59.6 | 16.1 |
| Sep 5 (mainline) | 41.2 | 54.6 | 13.5 |
| Sep 5 (noise) | 42.1 | 52.0 | 9.9 |
| Sep 5 (noise rep2) | 41.3 | 53.8 | 12.4 |
| Sep 4 (mainline) | 41.1 | 52.5 | 11.4 |
