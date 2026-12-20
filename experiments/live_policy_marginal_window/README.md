# Diagnosing the marginal eviction window

The [first marginal-cost comparison](../live_policy_marginal/README.md)
found no exchanges with a 32-block window and a 1 ms minimum expected
saving. The follow-up audits one September 3 cohort, then tests one
parameter change with the audit disabled.

## Diagnostic

The audit records how many victim groups cross the candidate window,
how many groups are already partial or lack usable recovery evidence,
how often a recipient lacks enough blocks, and how each feasible pair
compares with the gain threshold. These counters describe different units
and should be interpreted separately. The audit also evaluates, on the
same queue and logical timestamp, windows of 128 and 256 blocks at the
original threshold and a zero threshold at the original window. Only
the configured policy determines actual victims. The counterfactual
counts estimate opportunities in the original queue states. Applying an
exchange can change later queue states and their opportunities.

The audit uses one measured order and a separate warmup for each arm.
Its timing includes extra evaluations. The subsequent comparison
disables the audit and uses both policy orders with the same frozen
probabilities and recovery costs.

| Diagnostic setting | Allocations with an exchange, out of 151 |
| --- | ---: |
| Configured 32 blocks, 1 ms | 0 |
| 32 blocks, zero threshold | 0 |
| 128 blocks, 1 ms | 1 |
| 256 blocks, 1 ms | 7 |

With the configured window, 65 victim groups crossed the window and
114 groups within it were already partial. No pairing reached the
gain calculation with the 32-block window. At 256 blocks, there were
21 size-rejected recipient pairs and 29 feasible pairs, of which nine
passed the gain threshold. Multiple pairs in the same allocation
can contribute to those totals. We chose the 256-block window on the
September 3 diagnostic and retained the 1 ms threshold. The September 5
date is reserved for the transfer check and uses disjoint sessions.

[Diagnostic validation and counterfactual counts](audit_sep03/validation.json)

## Benchmark

The benchmark uses the pinned Qwen2.5-1.5B FP16 checkpoint on A6000 with
256 MiB of GPU KV and a common 4 GiB LMCache tier. Each date has three
16-session cohorts, both policy orders, 864 measured requests and 144
separate warmup requests. The September 3 workload hash matches the
original 256 MiB boundary comparison. The 256-block setting uses the
same frozen return model, cost profile, logical clock and 1 ms minimum
gain as the 32-block version.

| Trace | Policy | Mean return TTFT (ms) | Pooled p95 (ms) | CPU restores (of 192) | Restored tokens | Decision time (ms/request) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| September 3 | LRU | 52.06 | 66.15 | 136 | 442,784 | 0.00 |
| September 3 | Original StateValue | 53.07 | 67.09 | 144 | 430,816 | 1.04 |
| September 3 | Marginal, 256-block window | 53.46 | 65.98 | 128 | 439,296 | 1.01 |
| September 5 | LRU | 49.43 | 62.91 | 120 | 374,176 | 0.00 |
| September 5 | Original StateValue | 50.20 | 64.61 | 122 | 381,024 | 0.93 |
| September 5 | Marginal, 256-block window | 49.41 | 63.85 | 112 | 368,352 | 0.86 |

There were 308 reorders on September 3 and 380 on September 5. Against
LRU, September 3 had ten returns move from CPU restoration to a full GPU
hit and two move in the opposite direction. On September 5, eight returns
switched to a full GPU hit and zero switched to CPU restoration. The net
restore reduction transferred across the two dates. Mean TTFT favored
the wider rule in one of six ordered comparisons on September 3 and
four of six on September 5. On the latter date its pooled mean is within
0.03 ms of LRU and its pooled p95 is 0.95 ms higher. These observations
show an improvement in cache placement for these workloads, with
inconsistent improvement in end-to-end latency.

For both dates and all policies, all 144 distinct request cache paths
reproduced across the reverse order. All measured and warmup requests
passed token accounting and CPU log checks, with zero active preemptions
and zero measurement-time JIT warnings. One audit attempt and one
September 3 benchmark attempt ended with an LMCache lock timeout. Both
were retried from empty caches using the same settings. The results here
use the successful runs.

- September 3 [plot](sep03/live_policy_comparison.pdf), [paired data](sep03/paired.csv)
  and [validation](sep03/validation.json).
- September 5 [plot](sep05/live_policy_comparison.pdf), [paired data](sep05/paired.csv)
  and [validation](sep05/validation.json).

Raw runs are `runs/live-policy/marginal-audit-sep03-retry-01`,
`runs/live-policy/marginal-window256-sep03-20261210-111135-a2` and
`runs/live-policy/marginal-window256-sep05-20261210-111135-a1`.

## Reproduce

Use an A6000 allocation with the [CUDA 12.9 environment](../../docs/environment.md),
the pinned checkpoint, and the frozen return model and trace files
listed in the [final evaluation guide](../../docs/final-evaluation.md).
Run from the repository root. For the diagnostic, run only September 3,
replace `--marginal-window-blocks 256` with `--marginal-audit`, and use
`--arm-order listed --seeds 42`.

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trace=freeinference_trace/release/2026-08-30_2026-09-05/traces
stamp=$(date +%Y%m%d-%H%M%S)

for day in 03 05; do
  excluded=("$trace"/2026-09-0{1,2}.jsonl.zst)
  if [ "$day" = 05 ]; then excluded+=("$trace"/2026-09-0{3,4}.jsonl.zst); fi
  run="runs/live-policy/marginal-window256-sep$day-$stamp"
  python scripts/live_policy_interleaved.py --output "$run" \
    --plan runs/plans/native-lru-probe-v2.json \
    --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
    --costs experiments/recovery_cost_profile/results.json \
    --heldout-trace "$trace/2026-09-$day.jsonl.zst" \
    --calibration-exclude "$trace/2026-08-30.jsonl.zst" \
    --evaluation-exclude "${excluded[@]}" \
    --policies lru statevalue statevalue_marginal --marginal-window-blocks 256 \
    --gpu-bytes 268435456 --policy-clock logical --arm-order counterbalanced \
    --seeds 42 43 44 > "$run.log" 2>&1
  # Use a Python environment with Matplotlib for reporting.
  python3 -m statevalue.profiling.live_interleaved --run "$run" --output "$run/report"
done
```
