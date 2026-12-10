"""Validate and summarize a measured real-GPU policy pilot."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from statevalue.workloads.replay import percentile


def report(run, output, plots=True):
    config = json.loads((run / "config.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    trials = json.loads((run / "trials.json").read_text())
    with (run / "requests.csv").open() as stream:
        requests = list(csv.DictReader(stream))
    if not summary["passed"] or config["kind"] != "live_gpu_policy_pilot":
        raise ValueError("Require a completed live GPU experiment")
    policies = config.get("policies", ["lru", "statevalue"])
    cpu_enabled = config.get("cpu_budget_bytes", 0) > 0
    conditions = len(policies) * len(config["scenarios"])
    expected = (config["repeats"] + config["excluded_warmup_rounds"]) * conditions
    if len(trials) != expected or len(requests) != 4 * expected:
        raise ValueError("Missing or duplicated trials/requests")
    for row in requests:
        if int(row["output_tokens"]) != 32 or int(row["preemptions"]) != 0:
            raise ValueError("Invalid output/preemption evidence")
        if int(row["prompt_tokens"]) - int(row["gpu_hit_tokens"]) - int(row.get("cpu_restore_tokens") or 0) != int(row["computed_prefill_tokens"]):
            raise ValueError("Cache/prefill token accounting does not balance")
        if not 0 < float(row["ttft_ms"]) <= float(row["latency_ms"]):
            raise ValueError("Invalid measured timing")
    measured = [t for t in trials if t["stage"] == "measurement"]
    records, pairs = [], []
    for scenario in config["scenarios"]:
        for policy in policies:
            selected = [t for t in measured if t["scenario"] == scenario and t["policy"] == policy]
            if sorted(t["repeat"] for t in selected) != list(range(config["repeats"])):
                raise ValueError("Duplicate/missing paired rounds")
            samples = [r for r in requests if r["stage"] == "measurement" and r["scenario"] == scenario and r["policy"] == policy]
            returns = [r for r in samples if r["role"] == "return"]
            ttft = [float(r["ttft_ms"]) for r in returns]
            latency = [float(r["latency_ms"]) for r in returns]
            records.append(dict(scenario=scenario, policy=policy, n=len(selected),
                                prefix_tokens=selected[0]["prefix_tokens"],
                                return_ttft_median_ms=statistics.median(ttft),
                                return_ttft_q1_ms=percentile(ttft, .25), return_ttft_q3_ms=percentile(ttft, .75),
                                return_latency_median_ms=statistics.median(latency),
                                return_gpu_reuse_percent=100 * statistics.mean(int(r["gpu_hit_tokens"]) / selected[0]["prefix_tokens"] for r in returns),
                                return_cpu_restore_percent=100 * statistics.mean(int(r.get("cpu_restore_tokens") or 0) / selected[0]["prefix_tokens"] for r in returns),
                                total_cpu_restore_tokens=sum(int(r.get("cpu_restore_tokens") or 0) for r in samples) if cpu_enabled else None,
                                total_cpu_store_tokens=sum(int(r.get("cpu_store_tokens") or 0) for r in samples) if cpu_enabled else None,
                                cpu_store_server_ms_per_request=statistics.mean(float(r.get("cpu_store_server_ms") or 0) for r in samples) if cpu_enabled else None,
                                cpu_restore_server_ms_per_return=statistics.mean(float(r.get("cpu_restore_server_ms") or 0) for r in returns) if cpu_enabled else None,
                                return_storage_inclusive_latency_median_ms=statistics.median(float(r["storage_inclusive_latency_ms"]) for r in returns) if cpu_enabled else None,
                                cpu_drain_ms_per_request=statistics.mean(float(r.get("cpu_drain_ms") or 0) for r in samples) if cpu_enabled else None,
                                cpu_resident_bytes_max=max(int(r.get("cpu_resident_bytes") or 0) for r in samples) if cpu_enabled else None,
                                offload_control_ms_per_request=statistics.mean(float(r.get("offload_control_ms") or 0) for r in samples),
                                offload_invalidated_blocks=sum(int(r.get("offload_invalidated_blocks") or 0) for r in samples),
                                return_computed_prefill_mean=statistics.mean(int(r["computed_prefill_tokens"]) for r in returns),
                                total_computed_prefill_tokens=sum(int(r["computed_prefill_tokens"]) for r in samples),
                                total_gpu_hit_tokens=sum(int(r["gpu_hit_tokens"]) for r in samples),
                                evicted_cached_blocks=sum(int(r["evicted_cached_blocks"]) for r in samples),
                                decision_ms_per_request=statistics.mean(float(r["decision_ms"]) for r in samples),
                                common_hook_ms_per_request=statistics.mean(float(r["hook_ms"]) for r in samples),
                                active_preemptions=sum(int(r["preemptions"]) for r in samples),
                                cached_gpu_bytes_max=max(int(r["cached_gpu_bytes"]) for r in samples),
                                cuda_allocated_bytes_max=max(int(r["torch_allocated_bytes"]) for r in samples),
                                cuda_reserved_bytes_max=max(int(r["torch_reserved_bytes"]) for r in samples),
                                cuda_peak_allocated_bytes=max(int(r.get("torch_peak_allocated_bytes") or r["torch_allocated_bytes"]) for r in samples),
                                cuda_peak_reserved_bytes=max(int(r.get("torch_peak_reserved_bytes") or r["torch_reserved_bytes"]) for r in samples),
                                workload_requests_per_s=4 * len(selected) / sum(t["wall_ms"] / 1000 for t in selected)))
        for repeat in range(config["repeats"]):
            arm = {t["policy"]: t for t in measured if t["scenario"] == scenario and t["repeat"] == repeat}
            pairs.append(dict(scenario=scenario, repeat=repeat,
                              lru_minus_statevalue_ttft_ms=arm["lru"]["return_ttft_ms"] - arm["statevalue"]["return_ttft_ms"],
                              lru_minus_statevalue_latency_ms=arm["lru"]["return_latency_ms"] - arm["statevalue"]["return_latency_ms"]))
    output.mkdir(parents=True, exist_ok=False)
    result = dict(passed=True, raw_run=str(run), config=config, metrics=records, paired=pairs,
                  measured_requests=4 * conditions * config["repeats"],
                  excluded_warmup_requests=4 * conditions * config["excluded_warmup_rounds"])
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, rows in (("metrics.csv", records), ("paired.csv", pairs)):
        with (output / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ["# Real GPU policy pilot", "", "## Experiment", "",
             "Native vLLM block LRU versus StateValue ordering of the real GPU free-block queue. "
             "The model executes on the GPU and the selected blocks really lose prefix-cache residency. No installed vLLM files are changed. "
             "LRU ordering is unchanged; all arms have the same registration/allocation instrumentation.", "",
             f"GPU: {config['gpu']}; model Qwen2.5-1.5B FP16 at the recorded revision; GPU KV {config['gpu_kv_bytes']/2**20:g} MiB; "
             f"usable cache {config['usable_gpu_capacity_tokens']} tokens; CPU budget {config.get('cpu_budget_bytes',0)/2**30:g} GiB. "
             "Synchronous in-process vLLM, eager execution, one request at a time, 32 output tokens, seed 42. "
             "TTFT is engine submission to the first returned token, not HTTP or the earlier SSE timing definition.", "",
             f"{config['repeats']} paired measurement rounds per case after {config['excluded_warmup_rounds']} excluded warmup rounds. "
             "Each trial cold-resets prefix caching, requests A, B, C, then a returning prefix with a new 16-token suffix. "
             "Policy order cycles through permutations across rounds. Compilation/model startup are outside measurement; policy control overhead during allocation is included.", "",
             "A has synthetic fast-tool metadata (*Search), B/C slow-tool metadata (*Wait/Poll). "
             "The precomputed H=10s return table and earlier A6000 recovery profile produce the priorities. "
             "These are controlled scenarios, not held-out real tool executions or general task-success measurements.", "",
             "- `pressure_fast_return`: 4096-token prefixes, A is oldest but higher-valued; A returns.",
             "- `pressure_slow_return`: identical pressure, but B returns; a failure/boundary case for the value choice.",
             "- `fits_control`: 2048-token prefixes; all A/B/C prefixes fit and A returns.", "",
             "## Measured results", "", "| Case | Policy | Return TTFT median ms | Return latency median ms | GPU reuse % | CPU restore % | New prefill tokens/return | Policy ms/request |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        lines.append(f"| {r['scenario']} | {r['policy']} | {r['return_ttft_median_ms']:.3f} | {r['return_latency_median_ms']:.3f} | "
                     f"{r['return_gpu_reuse_percent']:.2f} | {r['return_cpu_restore_percent']:.2f} | {r['return_computed_prefill_mean']:.1f} | {r['decision_ms_per_request']:.4f} |")
    lines += ["", "GPU reuse is the fraction of the returning prefix's tokens, not a binary request hit rate. "
              "`metrics.csv` also contains eviction counts, common-hook overhead, allocated/reserved CUDA bytes, logical cached bytes, "
              "preemptions and serial workload requests/s. The last metric includes fixed tool-gap sleeps and is not saturated serving throughput.", "",
              "## Interpretation and limits", "",
              "The favorable case tests whether a probability/cost score can preserve an old valuable prefix under real memory pressure. "
              "The reverse-return case tests the cost of a wrong priority. The fitting control checks for unnecessary cache-path changes. "
              "All three cases must be reported; a favorable case alone does not establish general policy superiority.", "",
              ("All policies share completed write-through CPU storage and the same 4 GiB LMCache LRU budget. StateValue scores GPU retention relative to CPU restoration when a CPU copy is confirmed. "
               "The always-offload reference invalidates idle GPU lookup entries after storage is confirmed; it does not initiate a new copy at that moment. "
               "CPU restores are independently checked using connector token-source statistics and completed server-transfer logs. "
               "CPU-write/restore server times are transfer-path durations rounded by the server logger, not isolated PCIe measurements; they can overlap inference. "
               "Storage-inclusive latency and drain time include polling/housekeeping. GPU invalidation releases reusable cache capacity, not the reserved CUDA tensor allocation. "
               if cpu_enabled else "This minimum experiment isolates GPU retention versus discard; CPU restoration is inapplicable with a zero CPU budget. ") +
              "Selective priority is supported only for these independent full-attention prefixes; "
              "general shared-block ownership and concurrent scheduling remain outside this pilot. "
              "The earlier recovery-cost profile supplies scoring inputs, while all displayed timings here are newly measured in eager mode.", "",
              f"Raw run: `{run}`. Config, frozen-input hashes, runtime source snapshot, per-request measurements and exact allocated/evicted block IDs are retained.", ""]
    (output / "README.md").write_text("\n".join(lines))
    if plots:
        figures(result, output)
    return result


def figures(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), facecolor="#F7F8FA")
    policies = result["config"].get("policies", ["lru", "statevalue"])
    cpu_enabled = result["config"].get("cpu_budget_bytes", 0) > 0
    colors = ["#142536", "#0A7E80", "#7B8FA2"][:len(policies)]
    labels = [{"lru": "LRU + CPU" if cpu_enabled else "Native LRU", "statevalue": "StateValue", "offload_all": "Always offload"}[p] for p in policies]
    xs = list(range(len(policies)))
    titles = ["High-score old prefix returns", "Low-score prefix returns", "All prefixes fit"]
    for column, (scenario, title) in enumerate(zip(result["config"]["scenarios"], titles)):
        rows = [next(r for r in result["metrics"] if r["scenario"] == scenario and r["policy"] == p)
                for p in policies]
        medians = [r["return_ttft_median_ms"] for r in rows]
        errors = [[m - r["return_ttft_q1_ms"] for m, r in zip(medians, rows)],
                  [r["return_ttft_q3_ms"] - m for m, r in zip(medians, rows)]]
        axes[0, column].bar(xs, medians, color=colors, yerr=errors, capsize=5)
        axes[0, column].set_title(title)
        gpu = [r["return_gpu_reuse_percent"] for r in rows]
        if cpu_enabled:
            cpu = [r["return_cpu_restore_percent"] for r in rows]
            axes[1, column].bar(xs, gpu, color="#0A7E80", label="GPU")
            axes[1, column].bar(xs, cpu, bottom=gpu, color="#7B8FA2", label="CPU restore")
            axes[1, column].bar(xs, [max(0, 100-g-c) for g,c in zip(gpu,cpu)],
                                bottom=[g+c for g,c in zip(gpu,cpu)], color="#BD7E24", label="Recompute")
        else:
            axes[1, column].bar(xs, gpu, color=colors)
        axes[1, column].set_ylim(0, 105)
        for ax in axes[:, column]:
            ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
            ax.grid(axis="y", alpha=.15); ax.set_axisbelow(True)
            for side in ("top", "right"):ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("Measured return TTFT (ms)")
    axes[1, 0].set_ylabel("Returning prefix recovery source (%)" if cpu_enabled else "Returning prefix reused on GPU (%)")
    if cpu_enabled:
        axes[1, -1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Real GPU pilot: LRU, StateValue and CPU offload" if cpu_enabled else
                 "Real GPU end-to-end pilot: native LRU vs StateValue", weight="bold")
    cpu_label = f"CPU {result['config'].get('cpu_budget_bytes',0)/2**30:g} GiB"
    fig.text(.05, .015, f"A6000 / Qwen2.5-1.5B FP16; {result['config']['gpu_kv_bytes']/2**20:g} MiB GPU KV; {cpu_label}; {result['config']['repeats']} measured rounds after warmups; IQR. Controlled requests, eager vLLM; existing CPU copies.", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .95))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"live_policy_comparison.{ext}", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    report(args.run, args.output, plots=not args.no_plots)


if __name__ == "__main__":
    main()
