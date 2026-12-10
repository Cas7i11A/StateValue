"""Report matched GPU budget runs on one frozen held-out workload."""
import argparse
import csv
import json
from pathlib import Path

from statevalue.profiling.live_interleaved import dump_csv, report as single_report


def read_json(path):
    return json.loads(path.read_text())


def report(runs, output):
    configs = [read_json(run / "config.json") for run in runs]
    pairs = sorted(zip(configs, runs), key=lambda pair: pair[0]["gpu_kv_bytes"])
    budgets = [config["gpu_kv_bytes"] // 2**20 for config, _ in pairs]
    if len(set(budgets)) != len(budgets):
        raise ValueError("Budget runs must have distinct GPU capacities")
    reference = configs[0]
    invariant_fields = (
        "model", "gpu", "torch", "cpu_budget_bytes", "policy_clock", "policies",
        "reference_policy", "workload_sha256", "arm_order",
        "measurement_pairs_per_workload", "trace_audit", "inputs",
    )
    for config in configs:
        if any(config[field] != reference[field] for field in invariant_fields):
            raise ValueError("GPU budget runs must share inputs, experiment protocol, and runtime")
        if config["policies"] != ["lru", "statevalue"] or not config["trace_audit"]:
            raise ValueError("Expected held-out runs comparing LRU and original StateValue")
    if output.exists():
        raise FileExistsError(output)
    aggregates, comparisons, child_reports = [], [], []
    for (config, run), budget in zip(pairs, budgets):
        target = output / f"{budget}mib"
        result = single_report(run, target)
        if not result["validation"]["passed"]:
            raise ValueError(f"Run failed artifact validation: {run}")
        with (target / "requests.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["stage"] == "measurement" and r["role"] == "return"]
        token_split_fields = ("gpu_hit_tokens", "cpu_restore_tokens", "computed_prefill_tokens")
        appearances = {}
        for row in rows:
            key = (row["seed"], row["context"], row["turn"], row["policy"])
            token_split = tuple(int(row[field]) for field in token_split_fields)
            if appearances.setdefault(key, token_split) != token_split:
                raise ValueError(f"Changed cache path across paired orders: {key}")
        child_reports.append(dict(budget_mib=budget, run=str(run),
                                  independent_return_cases=len(appearances), **result["validation"]))
        by_policy = {row["policy"]: row for row in result["metrics"]}
        for row in by_policy.values():
            aggregates.append(dict(gpu_budget_mib=budget, actual_blocks=config["actual_blocks"],
                                   **row))
        for pair in result["paired"]:
            compare = dict(gpu_budget_mib=budget, **pair)
            for policy, label in (("lru", "lru"), ("statevalue", "statevalue")):
                selected = [r for r in rows if int(r["seed"]) == pair["seed"]
                            and int(r["pair_round"]) == pair["pair_round"] and r["policy"] == policy]
                compare[f"{label}_returns"] = len(selected)
                compare[f"{label}_cpu_restore_requests"] = sum(int(r["cpu_restore_tokens"]) > 0 for r in selected)
                compare[f"{label}_cpu_restore_tokens"] = sum(int(r["cpu_restore_tokens"]) for r in selected)
            comparisons.append(compare)
    dump_csv(output / "metrics.csv", aggregates)
    dump_csv(output / "paired.csv", comparisons)
    results = dict(shared_input_hash=reference["workload_sha256"], budgets_mib=budgets,
                   trace_audit=reference["trace_audit"], validation=child_reports,
                   metrics=aggregates, paired=comparisons)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    plot(results, output)
    return results


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg, navy, teal = "#F7F8FA", "#142536", "#0A7E80"
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), facecolor=bg)
    budgets = result["budgets_mib"]
    specs = (
        ("return_ttft_mean_ms", "Mean return TTFT", "Milliseconds"),
        ("return_ttft_p95_ms", "p95 return TTFT", "Milliseconds"),
        ("returning_requests_with_cpu_restore", "Returns needing CPU restore", "Share of returns (%)"),
    )
    for ax, (field, title, y_label) in zip(axes, specs):
        for policy, label, color, shift in (("lru", "Native LRU", navy, -.18),
                                            ("statevalue", "StateValue", teal, .18)):
            data = [next(row for row in result["metrics"] if row["gpu_budget_mib"] == b
                         and row["policy"] == policy) for b in budgets]
            values = [float(row[field]) for row in data]
            if field == "returning_requests_with_cpu_restore":
                values = [100*value/row["returns"] for value, row in zip(values, data)]
            bars = ax.bar([i + shift for i in range(len(budgets))], values, width=.34, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9, color=navy)
        ax.set(title=title, ylabel=y_label)
        ax.set_xticks(range(len(budgets)), [f"{b} MiB" for b in budgets])
        ax.set_ylim(0, ax.get_ylim()[1]*1.12)
        ax.set_facecolor(bg)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.14)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .89))
    for extension in ("pdf", "png"):
        fig.savefig(output / f"gpu_budget_comparison.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.runs) < 2:
        parser.error("Provide at least two runs")
    result = report(args.runs, args.output)
    print(json.dumps(result["validation"], indent=2))


if __name__ == "__main__":
    main()
