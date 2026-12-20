# Interleaved real-GPU policy comparison

## Scoring overhead on the September 3 boundary workload

This A6000 replay uses the same workload and frozen input hashes as the
[previous 256 MiB boundary case](../live_policy_final_budget/256mib/README.md).
It replays 48 held-out sessions in three cohorts. Each cohort runs all
three arms in two opposing orders. The scoring control executes
StateValue's probability and recovery-cost calculation under pressure
and uses the native LRU victim order. Full StateValue also sorts and
updates the free queue when its ranking calls for a different order.

| Arm | Mean return TTFT (ms) | p95 return TTFT (ms) | CPU restores (of 192 returns) | CPU restored tokens | Decision time per request (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native LRU | 173.73 | 305.85 | 136 | 442,784 | 0.00 |
| LRU with StateValue scoring | 171.56 | 313.87 | 136 | 442,784 | 0.47 |
| Full StateValue | 192.29 | 332.03 | 144 | 430,816 | 1.08 |

The scoring control exercised 894 allocations with scores and preserved
the LRU cache path for all 288 matched measured requests, including 192
returns. GPU hits, CPU restores and computed prefill token counts also
reproduced across opposing orders for all 144 distinct requests in each arm.

Scoring added 0.47 ms of measured decision time per request on average, or
0.55 ms among returns. Its end-to-end mean TTFT difference versus LRU
ranged from −26.34 to +24.74 ms across the six ordered pairs and averaged
−2.16 ms. The wall time differences are much larger than the score timer
and are mixed in sign across the two orders. Scoring alone therefore
accounts for only a small measured cost in this replay.

Full StateValue had a higher pooled mean TTFT than LRU by 18.57 ms
(10.7%) and was slower in four of the six ordered pairs. Its restored
token volume fell by 2.7% while eight more returns needed a CPU restore.
This reproduces the direction of the original pooled result. The full
policy changes both free-queue management and the recovery paths.
The three-arm test measures scoring separately, while the remaining
latency difference can reflect both of those changes and timing
variation. The three cohorts reuse the same sessions in the opposite
order, so the six differences describe the replay rather than six
independent workload samples.

### Reproduce this comparison

Use the [CUDA 12.9 environment](../../docs/environment.md), with the pinned
model already in the Hugging Face cache and the frozen return model and
trace inputs available. Run from the repository root.

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trace_dir=freeinference_trace/release/2026-08-30_2026-09-05/traces
run="runs/live-policy/scoring-overhead-$(date +%Y%m%d-%H%M%S)"

python scripts/live_policy_interleaved.py \
  --output "$run" --plan runs/plans/native-lru-probe-v2.json \
  --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
  --costs experiments/recovery_cost_profile/results.json \
  --heldout-trace "$trace_dir/2026-09-03.jsonl.zst" \
  --calibration-exclude "$trace_dir/2026-08-30.jsonl.zst" \
  --evaluation-exclude "$trace_dir"/2026-09-0{1,2}.jsonl.zst \
  --policies lru statevalue_score_only statevalue \
  --gpu-bytes 268435456 --policy-clock logical --arm-order counterbalanced \
  --seeds 42 43 44 > "$run.log" 2>&1

# Use a Python environment with Matplotlib for reporting.
python3 -m statevalue.profiling.live_interleaved --run "$run" --output "$run/report"
```

## Generated measurement summary

Paired comparisons use lru as the reference under sustained idle cache pressure with a common CPU tier.

Policies: lru, statevalue_score_only, statevalue. Qwen2.5-1.5B-Instruct FP16, 256 MiB GPU KV, 4 GiB LMCache write-through CPU tier. 3 workloads (2 paired replays per workload) of 16 independent sessions with three requests each. 864 measured requests (576 returning), plus 144 excluded warmup requests. All requests generate 32 tokens. GPU/CPU token sources are checked against completed CPU transfer logs.

| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |
|---|---|---:|---:|---:|---:|
| heldout_trace | lru | 173.73 | 305.85 | 32.0 | 68.0 |
| heldout_trace | statevalue_score_only | 171.56 | 313.87 | 32.0 | 68.0 |
| heldout_trace | statevalue | 192.29 | 332.03 | 33.8 | 66.2 |

Positive paired savings favor the named policy over lru. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.

Held-out FreeInference tool chains with synthetic token IDs and a stable shared prefix per session. Observed end-to-next-start gaps set the logical clock. Session starts are spread within ten seconds. Inference takes zero logical time and TTFT is measured in real GPU wall time.

Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.

TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.

Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `runs/live-policy/scoring-overhead-inprocess-01`.
