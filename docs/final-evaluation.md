# Final evaluation

The report summarizes measured results preserved at commit `3f5b57e`.
The experiment runners save the source and input hashes for each original
run. Use those recorded hashes when checking exact provenance.

| Report result | Committed evidence |
| --- | --- |
| September 4 four-policy main comparison | [Metrics](../experiments/live_policy_heldout_four/metrics.csv), [ordered pairs](../experiments/live_policy_heldout_four/paired.csv), [trace and accounting checks](../experiments/live_policy_heldout_four/README.md) |
| September 5 replication | [Across-date metrics](../experiments/live_policy_mean_duration_replication/across_dates.csv), [replay and checks](../experiments/live_policy_mean_duration_replication/README.md) |
| Size normalization ablation | [Metrics by length](../experiments/live_policy_size_ablation/size_effect_by_length.csv), [ordered pairs](../experiments/live_policy_size_ablation/paired.csv) |
| Elapsed waiting time ablation | [Metrics and checks](../experiments/live_policy_elapsed_ablation/README.md), [ordered pairs](../experiments/live_policy_elapsed_ablation/paired.csv) |
| September 3 budget boundary case | [Cross-date summary](../experiments/live_policy_final_budget/heldout_summary.csv), [ordered pairs by budget](../experiments/live_policy_final_budget/paired.csv) |

The [supplementary scoring control](../experiments/live_policy_scoring_overhead/README.md)
replays the September 3 256 MiB workload and measures the cost of scoring
while preserving native LRU placement.

For each cohort in the main comparison, negate `ttft_mean_saving_ms` for
the StateValue rows and average the two orders. A positive difference
means that StateValue has higher TTFT. Pooled p95 is computed across
return requests in both orders. The two orders in a cohort reuse the
same sessions.

## Build the report

From the repository root, run LaTeX twice to resolve citations.

```bash
build_dir=$(mktemp -d)
for pass in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error \
    -output-directory="$build_dir" presentation/StateValue_Final_Report.tex
done
cp "$build_dir/StateValue_Final_Report.pdf" presentation/
```

## Replay the September 4 comparison

Use the [validated CUDA 12.9 environment](environment.md) and a GPU
allocation. The command uses the frozen Qwen checkpoint from the activation
script, the committed probe plan and recovery profile, and the frozen
calibration artifacts from the original run. Restore
`runs/live-policy/four-logical-02/fitted-return-model.json` from the original
workspace. The calibration config is already tracked. The input hashes are
in `runs/live-policy/heldout-four-01/config.json`.

Place the August 30 and September 1--4 FreeInference files in the
directory below. August 30 and September 1--3 serve as session ID exclusion
inputs. September 4 supplies the replay sessions.

```bash
source environment/activate-cu129.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=1
trace_dir=freeinference_trace/release/2026-08-30_2026-09-05/traces
output="runs/live-policy/heldout-four-rerun-$(date +%Y%m%d-%H%M%S)"

python scripts/live_policy_interleaved.py \
  --output "$output" \
  --plan runs/plans/native-lru-probe-v2.json \
  --return-model runs/live-policy/four-logical-02/fitted-return-model.json \
  --mean-waits-from runs/live-policy/four-logical-02/config.json \
  --costs experiments/recovery_cost_profile/results.json \
  --heldout-trace "$trace_dir/2026-09-04.jsonl.zst" \
  --calibration-exclude "$trace_dir/2026-08-30.jsonl.zst" \
  --evaluation-exclude "$trace_dir"/2026-09-0{1,2,3}.jsonl.zst \
  --policies lru fixed_ttl mean_duration statevalue \
  --fixed-ttl 10 --gpu-bytes 268435456 \
  --policy-clock logical --arm-order counterbalanced --seeds 42 43 44

python -m statevalue.profiling.live_interleaved \
  --run "$output" --output "$output/report"
```

The reporting command requires Matplotlib. Run it with a Python interpreter
that has Matplotlib installed. The CUDA environment is needed for the replay.

Check the new report's `validation.json` for 1,152 measured requests,
192 warmups, verified CPU logs, exact token accounting and zero
preemptions. Compare the workload and cache token splits against the
committed evidence. Compare latency within each pair of replays, since
the original and rerun can have different absolute timings.
