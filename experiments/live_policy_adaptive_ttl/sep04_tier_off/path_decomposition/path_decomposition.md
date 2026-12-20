| Run | Policy | Misses LRU → policy | Miss→hit | Hit→miss | Path-change saving (ms) | Same-path difference (ms) | Total saving (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sep 4, tier off | adaptive_ttl | 156 → 158 | 0 | 2 | -1.09 | -1.34 | -2.44 |
| Sep 4, tier off | fixed_ttl | 156 → 162 | 0 | 6 | -3.24 | -0.83 | -4.06 |
| Sep 4, tier off | mean_duration | 156 → 154 | 14 | 12 | +2.11 | -1.66 | +0.45 |
| Sep 4, tier off | statevalue | 156 → 154 | 10 | 8 | +2.55 | -1.86 | +0.68 |
| Sep 4, tier off | statevalue_oracle_no_end | 156 → 148 | 16 | 8 | +3.91 | +3.29 | +7.21 |

| Run | LRU GPU-hit mean (ms) | LRU miss mean (ms) | Miss penalty (ms) |
|---|---:|---:|---:|
| Sep 4, tier off | 31.5 | 103.3 | 71.8 |
