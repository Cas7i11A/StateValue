# Frozen StateValue on a third held-out FreeInference workload

This experiment compares native vLLM block LRU and original StateValue on
the same 48 sessions from the September 3 file in `freeinference_trace`.
The workload excludes IDs from the August 30 calibration file and the
September 1 and 2 evaluation files. It preserves the source tool categories
and 96 observed within-session gaps. Prompt IDs are synthetic, built from
the source common prefixes and capped at 4,096 tokens. Session starts use
the same controlled 10-second window and inference is serial.

The original probability table and recovery profile are frozen. Both
budgets use the pinned Qwen2.5-1.5B-Instruct FP16 model and a common 4 GiB
LMCache CPU tier. Each GPU budget uses three session cohorts and both
policy orders after a shared warmup. The 256 MiB run precedes the 512 MiB
run, so absolute differences in latency between budgets can also
reflect changes over time. Policy differences are paired within budget.

| GPU KV | Policy | Mean return TTFT | p95 return TTFT | Returns needing CPU restore | CPU restored tokens | GPU prefix reuse |
|---|---|---:|---:|---:|---:|---:|
| 256 MiB | Native LRU | 83.54 ms | 132.11 ms | 136 / 192 | 442,784 | 31.98% |
| 256 MiB | StateValue | 89.75 ms | 160.70 ms | 144 / 192 | 430,816 | 33.82% |
| 512 MiB | Native LRU | 65.73 ms | 109.63 ms | 70 / 192 | 215,584 | 66.88% |
| 512 MiB | StateValue | 72.71 ms | 150.76 ms | 70 / 192 | 203,264 | 68.78% |

StateValue reduces restored token volume by 2.7% at 256 MiB and 5.7%
at 512 MiB. Its pooled mean return TTFT is higher by 7.4% and 10.6%,
respectively, and it wins zero and one of six mean TTFT pairs. Its
decision overhead averages 0.90 ms and 1.21 ms per request at the
two budgets. The experiment does not isolate how much of the observed
TTFT difference comes from ranking overhead versus the recovery path.

Across the three held-out dates at 256 MiB, each date has lower
aggregate restored token volume under StateValue. Its mean return
TTFT is 2.9% higher on September 1, 8.4% lower on September 2, and 7.4%
higher on September 3. The result supports a consistent reduction in
restored tokens across these replay samples, with latency benefits
depending on workload. Restore frequency is not always improved.

The size and elapsed-time ablations, plus the complete-prefix bonus
validation, describe separate mechanisms. They are exploratory variants.
The held-out primary comparison keeps the original policy fixed. This
evaluation concerns GPU eviction order with pre-existing CPU copies.
It does not measure concurrency, original task correctness, or
demand-triggered CPU admission.

Each budget contributed 576 measured requests and 96 excluded warmup
requests. Both pass source and workload hashes, all-request CPU log and
token accounting, and zero preemptions. Matching cases produce identical
cache token splits across the two orders at each budget. Both owned
LMCache services stopped and the GPU returned to idle.

See `heldout_summary.csv` for the cross-date comparison,
`paired.csv` for within-budget estimates, and `gpu_budget_comparison.pdf`
for the budget figure. Raw runs: `runs/live-policy/final-trace-256mib-01`
and `runs/live-policy/final-trace-512mib-01`.
