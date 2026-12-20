# Marginal recovery cost under GPU pressure

The experiment compares native LRU, the original StateValue policy, and
one local eviction rule using the same frozen return probabilities. The
September 3 cohort is the previously observed boundary case. September 5
is a separate workload for evaluating this variant, with session IDs
from calibration and September 1–4 excluded. The variant and its
parameters were fixed before either run. Each date uses the first
16-session cohort (seed 42) with both policy orders and one excluded
warmup per arm. Both runs use A6000, 256 MiB of GPU KV, a 4 GiB LMCache
tier, the pinned Qwen2.5-1.5B FP16 checkpoint and the logical clock.

## Variant

At each pressured allocation, the controller starts with the native LRU
victims. It examines up to 32 victims near the allocation boundary and
up to 32 blocks immediately after it. It can exchange all selected blocks
from one intact prefix for the same number of blocks from one other
prefix. Both prefixes need confirmed CPU copies. The rest of the LRU
queue stays in its original order. Active blocks remain protected by the
allocator.

The expected increase in recovery time from an eviction is the
conditional return probability times the increase in a simple recovery
cost curve. The curve is zero for a complete GPU hit and
`12 ms + 4 ms × missing_tokens / 4096` when restoration is required.
These heuristic constants are informed by the partial recovery sweep.
The controller performs at most one exchange per allocation, and only
when the estimated reduction in recovery cost exceeds 1 ms. The exchange
can protect only a prefix whose entire group of LRU victims fits within
the candidate window, so the policy may improve some placements and
leave others to LRU.

## Results

| Trace date | Policy | Mean return TTFT (ms) | p95 return TTFT (ms) | CPU restores (of 64 returns) | CPU restored tokens | Decision time (ms/request) | Reorders |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| September 3 | Native LRU | 52.64 | 67.25 | 48 | 137,216 | 0.00 | 0 |
| September 3 | Original StateValue | 54.58 | 70.12 | 46 | 134,080 | 1.12 | 90 |
| September 3 | Marginal StateValue | 49.68 | 60.20 | 48 | 137,216 | 0.40 | 0 |
| September 5 | Native LRU | 49.82 | 62.07 | 40 | 121,920 | 0.00 | 0 |
| September 5 | Original StateValue | 56.35 | 62.43 | 46 | 143,776 | 0.89 | 86 |
| September 5 | Marginal StateValue | 48.11 | 58.98 | 40 | 121,920 | 0.36 | 0 |

The local rule scored 302 and 278 allocations on the two dates and made
zero exchanges. Its GPU, CPU, and computed prefill token counts match
native LRU for every measured request across the two orders, 96 per
date. Consequently, its lower pooled TTFT cannot be attributed to an
improvement in cache placement. Original StateValue changed the cache
path on both dates. It decreased CPU restores by two on September 3
and increased them by six on September 5, with higher mean return TTFT
on both dates.

Each date passed checks for 288 measured requests and 144 excluded
warmups, including token accounting, CPU transfer logs, source hashes
and zero active preemptions. The dates used identical parameter and
source snapshots and zero overlapping evaluation sessions. Each date
contributes a single cohort, and each cohort is reused in its second
run order. The data describe a boundary case for this local exchange
rule. The run records establish that no exchange passed all filters.
They do not distinguish the filters that rejected otherwise
promising exchanges. A follow-up can instrument these filters on the
September 3 development case before changing the candidate window,
exchange grouping, or gain threshold.

- September 3 [figure](sep03/live_policy_comparison.pdf),
  [paired data](sep03/paired.csv), and [validation](sep03/validation.json).
- September 5 [figure](sep05/live_policy_comparison.pdf),
  [paired data](sep05/paired.csv), and [validation](sep05/validation.json).

Raw replay directories are `runs/live-policy/marginal-sep03-20261210-102740`
and `runs/live-policy/marginal-sep05-20261210-102740`.

## Reproduce

Use an A6000 allocation with the [CUDA 12.9 environment](../../docs/environment.md)
and the pinned checkpoint available in the Hugging Face cache. The
[final evaluation guide](../../docs/final-evaluation.md) identifies
the frozen calibration artifacts. Run from the repository root.

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trace_dir=freeinference_trace/release/2026-08-30_2026-09-05/traces
stamp=$(date +%Y%m%d-%H%M%S)

for day in 03 05; do
  excluded=("$trace_dir"/2026-09-0{1,2}.jsonl.zst)
  if [ "$day" = 05 ]; then
    excluded+=("$trace_dir"/2026-09-0{3,4}.jsonl.zst)
  fi
  run="runs/live-policy/marginal-sep$day-$stamp"
  python scripts/live_policy_interleaved.py \
    --output "$run" --plan runs/plans/native-lru-probe-v2.json \
    --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
    --costs experiments/recovery_cost_profile/results.json \
    --heldout-trace "$trace_dir/2026-09-$day.jsonl.zst" \
    --calibration-exclude "$trace_dir/2026-08-30.jsonl.zst" \
    --evaluation-exclude "${excluded[@]}" \
    --policies lru statevalue statevalue_marginal \
    --gpu-bytes 268435456 --policy-clock logical --arm-order counterbalanced \
    --seeds 42 > "$run.log" 2>&1
  python3 -m statevalue.profiling.live_interleaved --run "$run" --output "$run/report"
done
```
