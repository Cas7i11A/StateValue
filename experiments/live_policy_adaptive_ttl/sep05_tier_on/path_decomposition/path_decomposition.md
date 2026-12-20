| Run | Policy | Misses LRU → policy | Miss→hit | Hit→miss | Path-change saving (ms) | Same-path difference (ms) | Total saving (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sep 5, tier on | adaptive_ttl | 120 → 124 | 0 | 4 | -0.19 | -0.58 | -0.77 |
| Sep 5, tier on | fixed_ttl | 120 → 126 | 0 | 6 | -0.38 | -0.62 | -0.99 |
| Sep 5, tier on | mean_duration | 120 → 138 | 12 | 30 | -1.08 | -0.89 | -1.96 |
| Sep 5, tier on | statevalue | 120 → 122 | 14 | 16 | -0.32 | -0.45 | -0.77 |
| Sep 5, tier on | statevalue_oracle_no_end | 120 → 106 | 26 | 12 | +0.38 | -0.56 | -0.19 |

| Run | LRU GPU-hit mean (ms) | LRU miss mean (ms) | Miss penalty (ms) |
|---|---:|---:|---:|
| Sep 5, tier on | 40.2 | 50.0 | 9.8 |
