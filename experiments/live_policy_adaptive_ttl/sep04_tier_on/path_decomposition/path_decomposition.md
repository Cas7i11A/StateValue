| Run | Policy | Misses LRU → policy | Miss→hit | Hit→miss | Path-change saving (ms) | Same-path difference (ms) | Total saving (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sep 4, tier on | adaptive_ttl | 156 → 158 | 0 | 2 | -0.12 | -14.44 | -14.56 |
| Sep 4, tier on | fixed_ttl | 156 → 162 | 0 | 6 | -2.01 | -10.60 | -12.60 |
| Sep 4, tier on | mean_duration | 156 → 146 | 18 | 8 | +1.06 | -1.95 | -0.90 |
| Sep 4, tier on | statevalue | 156 → 148 | 16 | 8 | +0.75 | -4.94 | -4.19 |
| Sep 4, tier on | statevalue_oracle_no_end | 156 → 132 | 28 | 4 | +1.70 | +5.46 | +7.16 |

| Run | LRU GPU-hit mean (ms) | LRU miss mean (ms) | Miss penalty (ms) |
|---|---:|---:|---:|
| Sep 4, tier on | 45.9 | 60.3 | 14.4 |
