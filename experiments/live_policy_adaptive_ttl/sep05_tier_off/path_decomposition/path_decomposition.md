| Run | Policy | Misses LRU → policy | Miss→hit | Hit→miss | Path-change saving (ms) | Same-path difference (ms) | Total saving (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Sep 5, tier off | adaptive_ttl | 120 → 124 | 0 | 4 | -2.14 | -3.11 | -5.25 |
| Sep 5, tier off | fixed_ttl | 120 → 126 | 0 | 6 | -2.87 | -2.30 | -5.17 |
| Sep 5, tier off | mean_duration | 120 → 140 | 12 | 32 | -8.05 | -4.98 | -13.03 |
| Sep 5, tier off | statevalue | 120 → 124 | 14 | 18 | -0.21 | +0.79 | +0.58 |
| Sep 5, tier off | statevalue_oracle_no_end | 120 → 114 | 20 | 14 | +3.75 | +3.22 | +6.97 |

| Run | LRU GPU-hit mean (ms) | LRU miss mean (ms) | Miss penalty (ms) |
|---|---:|---:|---:|
| Sep 5, tier off | 31.7 | 103.8 | 72.1 |
