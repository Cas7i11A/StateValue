# Tool-related waiting-gap profiling

## Purpose

Measure observed waiting-time distributions and conditional remaining-return frequencies. Test an exploratory elapsed-only forecaster on held-out source sessions. These are statistical inputs/diagnostics, not a StateValue policy evaluation.

## Definition and source

T=(next request start_ms - previous request end_ms)/1000; adjacent contiguous steps, tool-triggered next request in same turn, model/provider unchanged, no subagents. Batches count as one gap.

Analyzed 25 local records / 1375 requests; 1224 eligible gaps from 25 source sessions. No replay time scaling is applied.

Excluded adjacent transitions: `{"not_serial_tool_chain": 125, "model_or_provider_change": 1}`. Batched gaps: 97; single-call gaps: 1127. Terminal tool calls without a next request: 3 sessions; no return/no censoring duration is imputed.

[Official trace-format reference](https://github.com/HarvardMadSys/freeinference_agentic_trace#trace-format) identifies tool latency as the gap to the next LLM request. In this local input, 1224 / 1224 eligible gaps match all attached tool latency fields, so those fields are not independent tool-runtime evidence.

## Distribution

| Metric | Seconds |
|---|---:|
| min_s | 0.498 |
| median_s | 8.093 |
| mean_s | 25.692 |
| p75_s | 19.178 |
| p90_s | 41.177 |
| p95_s | 74.747 |
| p99_s | 210.809 |
| max_s | 5833.812 |

Sensitivity excluding the explicit Ask User category (descriptive only; main analysis unchanged): n=1216, median=8.063 s, P95=74.676 s.

## Conditional rates

Estimator: count(t < T ≤ t + H) / count(T > t), conditional on observed eligible returns. Fixed windows H=1 and 10 seconds; no horizon optimization. Intervals resample whole source sessions, retaining within-session dependence. Solid curves require the configured gap and source-session support; unsupported estimates remain in the CSV.

| H (s) | Already waited (s) | Risk gaps | Risk sessions | Return frequency | Session-bootstrap interval |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 1224 | 25 | 0.044 | 0.003–0.100 |
| 1 | 0.5 | 1223 | 25 | 0.063 | 0.013–0.119 |
| 1 | 1 | 1170 | 25 | 0.045 | 0.020–0.080 |
| 1 | 2 | 1117 | 24 | 0.060 | 0.020–0.114 |
| 1 | 5 | 755 | 19 | 0.065 | 0.041–0.110 |
| 1 | 10 | 545 | 16 | 0.031 | 0.016–0.053 |
| 1 | 30 | 191 | 12 | 0.073 | 0.000–0.196 |
| 1 | 60 | 82 | 8 | 0.024 | 0.000–0.065 |
| 1 | 120 | 39 | 8 | 0.000 | 0.000–0.000 |
| 10 | 0 | 1224 | 25 | 0.555 | 0.419–0.706 |
| 10 | 0.5 | 1223 | 25 | 0.563 | 0.422–0.713 |
| 10 | 1 | 1170 | 25 | 0.549 | 0.415–0.712 |
| 10 | 2 | 1117 | 24 | 0.547 | 0.410–0.714 |
| 10 | 5 | 755 | 19 | 0.424 | 0.333–0.539 |
| 10 | 10 | 545 | 16 | 0.483 | 0.341–0.642 |
| 10 | 30 | 191 | 12 | 0.325 | 0.173–0.528 |
| 10 | 60 | 82 | 8 | 0.146 | 0.026–0.265 |
| 10 | 120 | 39 | 8 | 0.154 | 0.030–0.455 |

## Exploratory leave-one-session-out check

For each source session, fit on every other session and predict only the held-out session. At fixed landmarks t=0,1,5,10,30 seconds, score whether the next request arrives within H among gaps still at risk. No held-out durations, latency fields, outcomes or identifiers are training features. Unsupported training landmarks are skipped for every compared model.

Compare (1) training start-window empirical frequency reused at every age, (2) an exponential distribution fitted using the training mean, and (3) the training conditional frequency at each elapsed landmark. Empirical frequencies use Beta(1,1) smoothing. The mean-exponential baseline is a forecasting assumption, not an implementation of the mean-duration cache policy.

Brier score is squared probability error (lower is better). Training empirical rates are gap-weighted; macro Brier weights tested source sessions equally. Both macro and pooled scores are preserved because long sessions contribute unevenly. Repeated landmarks from one gap and overlapping training folds are not independent samples; no significance test is claimed.

| H (s) | Held-out sessions | Scored landmark examples | Constant frequency | Mean-exponential | Elapsed conditional |
|---:|---:|---:|---:|---:|---:|
| 1 | 25 | 3885 | 0.0579 | 0.0579 | 0.0580 |
| 10 | 25 | 3885 | 0.2352 | 0.3635 | 0.2360 |

## Limits and attribution

- 1 local input file(s), 25 contributing source sessions; not the entire released dataset.
- Only observed eligible completed returns are included. Terminal calls without follow-up are counted separately, not treated as zero gaps or non-return labels.
- Tool latency_ms is a request-gap field, not independent execution-time profiling; batched calls do not yield independent timing samples.
- Request gaps can include orchestration, communication and other overhead; no tool-runtime attribution is made.
- Session-bootstrap intervals do not account for repeated-user dependence or source selection bias.
- Conditional frequency changes do not alone establish forecasting accuracy or cache-policy benefit.
- Risk-set composition changes with elapsed time; aggregate curves can reflect session/tool mixtures, not a causal within-tool aging effect.
- Held-out checks are retrospective and session-held-out, not user-held-out, chronological or deployment evaluation.
- Small category and long-tail risk sets limit reliable tool-specific conclusions.
- Waiting gaps are a mixed-source-model/harness trace analysis; the A6000 Qwen recovery-cost microbench is separate. No joint probability/cost model or policy benefit is estimated.

Nixon et al. (2026), From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads, doi:10.5281/zenodo.23903440. Dataset license: CC-BY-4.0.
[Dataset](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace). Source hashes, audit counts, risk-set sizes, bootstrap configuration and all held-out predictions are preserved.


## Interpretation

### What the experiment asks

Describe observed tool-related waiting gaps, then check whether an elapsed-only conditional frequency generalizes to a held-out source session. This complements the measured recovery-cost term; it is not a StateValue evaluation.

### Observations

The local file contains 25 sessions and 1,375 requests. Of 1,350 adjacent pairs, 1,224 are eligible completed tool-related gaps (1,127 single-call gaps and 97 batch gaps). Another 125 pairs are not serial tool-chain transitions and one changes model/provider. Three sessions end with a tool call and no next request; those are unknown follow-ups, not zero gaps or negative return labels.

Median gap: 8.093 s; mean: 25.692 s; P95: 74.747 s; maximum: 5833.812 s. No tail trimming or replay time scaling was applied.

For H=10 s, the gap-weighted empirical return frequency is 55.5% at t=0 (1,224 gaps / 25 sessions), 48.3% after 10 s (545 / 16), and 32.5% after 30 s (191 / 12). It is not a monotone curve. Session-bootstrap intervals are wide and overlap. At 60 s only eight sessions remain, below the predefined session support threshold.

Weighting matters: the initial H=10 s rate is 55.5% with one vote per gap, but 71.8% with equal votes per source session. The largest session contributes 224 gaps. Population mixtures can therefore affect apparent elapsed-time patterns.

### Held-out prediction result

The primary equal-session mean Brier score at H=10 s is 0.2352 for the constant-frequency baseline and 0.2360 for the simple elapsed-conditional estimator (lower is better). There is no macro Brier improvement in this local check; 8 sessions improve and 17 worsen. No significance claim is made.

Pooled-example Brier moves in the opposite direction (0.2632 to 0.2591). Both summaries are disclosed; the pooled improvement is not substituted for the primary equal-session result. H=1 s also shows no macro improvement. Training and test source sessions are disjoint, but this is a small retrospective diagnostic, not chronological/user-held-out deployment validation.

### Midterm interpretation

The waiting-time distribution is heterogeneous and long-tailed. This motivates studying return-time models, but the aggregate conditional curve alone is insufficient evidence that elapsed waiting improves prediction. A simple elapsed-only gap-weighted estimator did not improve the equal-session held-out score here. More data and conditioning on available tool/context features are justified next steps; no StateValue or TTL superiority has been established.

The official trace format defines tool latency as the gap to the next LLM request. All 1,224 eligible local gaps match the attached latency fields, so they are not independent tool-runtime measurements. The rates are conditional on observed eligible returns; eventual non-return probability is unmeasured.

Extraction rules, support thresholds, uncertainty, forecast baselines and attribution are listed above.

Sensitivity excluding explicit Ask User gaps leaves 1,216 observations, median 8.063 s and P95 74.676 s. The main estimates and held-out evaluation retain all eligible gaps.
