"""Aggregate paired simulations and plot estimated costs, never measured latency."""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
import statistics


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(runs):
    grouped = defaultdict(list)
    for run in runs:
        key = (run["mode"], run["write_ms_per_mib"], run["gpu_bytes"], run["cpu_bytes"], run["layout_seed"], run["policy"])
        grouped[key].append(run)
    rows = []
    for key, group in sorted(grouped.items()):
        mode, rate, gpu, cpu, seed, policy = key
        requests = sum(r["counts"]["requests"] for r in group)
        returning = sum(r["returning_requests"] for r in group)
        paths = {path: sum(r["returning_path_counts"].get(path, 0) for r in group)
                 for path in ("retain", "offload", "discard")}
        rows.append(dict(mode=mode, write_ms_per_mib=rate, gpu_mib=gpu / 2**20,
                         cpu_mib=cpu / 2**20, layout_seed=seed, policy=policy,
                         requests=requests, returning_requests=returning,
                         returning_recovery_ms=sum(r["returning_recovery_ms"] for r in group),
                         mean_returning_recovery_ms=sum(r["returning_recovery_ms"] for r in group) / returning,
                         mean_modeled_total_ms=sum(r["modeled_total_ms"] for r in group) / requests,
                         assumed_write_ms=sum(r["assumed_write_ms"] for r in group),
                         gpu_hit_rate=paths["retain"] / returning,
                         cpu_restore_rate=paths["offload"] / returning,
                         recompute_rate=paths["discard"] / returning,
                         gpu_evictions=sum(r["counts"].get("gpu_evictions", 0) for r in group),
                         cpu_evictions=sum(r["counts"].get("cpu_evictions", 0) for r in group),
                         offload_actions=sum(r["counts"].get("offload", 0) for r in group),
                         discard_actions=sum(r["counts"].get("discard", 0) for r in group)))
    return rows


def paired(rows):
    grouped = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ("mode", "write_ms_per_mib", "gpu_mib", "cpu_mib", "layout_seed"))
        grouped[key][row["policy"]] = row
    result = []
    for key, policies in sorted(grouped.items()):
        baseline = policies.get("lru")
        if baseline is None:
            continue
        for name, row in sorted(policies.items()):
            if name == "lru":
                continue
            metric = "mean_returning_recovery_ms" if key[0] == "write_through" else "mean_modeled_total_ms"
            saving = baseline[metric] - row[metric]
            result.append(dict(mode=key[0], write_ms_per_mib=key[1], gpu_mib=key[2], cpu_mib=key[3],
                               layout_seed=key[4], policy=name, metric=metric,
                               lru_ms=baseline[metric], policy_ms=row[metric], saving_ms=saving,
                               saving_percent=100 * saving / baseline[metric]))
    return result


def figures(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"lru": "#142536", "statevalue": "#0A7E80", "statevalue_no_history": "#BD7E24",
              "fixed_ttl": "#6266A4", "mean_duration": "#A75B34"}
    labels = {"lru": "Simulated prefix LRU", "statevalue": "StateValue", "statevalue_no_history": "StateValue: no history",
              "fixed_ttl": "Fixed TTL", "mean_duration": "Mean duration"}
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})

    def curves(ax, selected, metric):
        for policy in sorted({r["policy"] for r in selected}):
            grouped = defaultdict(list)
            for row in selected:
                if row["policy"] == policy:
                    grouped[row["gpu_mib"]].append(row[metric])
            xs = sorted(grouped)
            ax.plot(xs, [statistics.mean(grouped[x]) for x in xs], "-o", color=colors[policy], label=labels[policy])
            ax.fill_between(xs, [min(grouped[x]) for x in xs], [max(grouped[x]) for x in xs], color=colors[policy], alpha=.12)
        ax.set_xlabel("GPU prefix capacity (MiB)")
        ax.grid(alpha=.18)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    primary = [r for r in rows if r["mode"] == "write_through"]
    cpus = sorted({r["cpu_mib"] for r in primary})
    fig, axes = plt.subplots(1, len(cpus), figsize=(5 * len(cpus), 4.5), squeeze=False, sharey=True, facecolor="#F7F8FA")
    for ax, cpu in zip(axes[0], cpus):
        curves(ax, [r for r in primary if r["cpu_mib"] == cpu], "mean_returning_recovery_ms")
        ax.set_title(f"CPU tier: {cpu:g} MiB")
    axes[0][0].set_ylabel("Estimated recovery cost per return (ms)")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Offline placement comparison — shared write-through CPU admission", weight="bold")
    fig.text(.05, .015, "Fixed synthetic prefixes; real within-session timing; A6000 recovery medians. Bands: range across arrival layouts, not confidence intervals. CPU writes excluded.", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, .92))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"policy_comparison.{ext}", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    demand = [r for r in rows if r["mode"] == "on_eviction" and r["cpu_mib"] > 0]
    if demand:
        cpu = min(r["cpu_mib"] for r in demand)
        rates = sorted({r["write_ms_per_mib"] for r in demand if r["cpu_mib"] == cpu})
        fig, axes = plt.subplots(1, len(rates), figsize=(5 * len(rates), 4.5), squeeze=False, facecolor="#F7F8FA")
        for ax, rate in zip(axes[0], rates):
            curves(ax, [r for r in demand if r["cpu_mib"] == cpu and r["write_ms_per_mib"] == rate], "mean_modeled_total_ms")
            ax.set_title(f"Assumed CPU write: {rate:g} ms/MiB")
        axes[0][0].set_ylabel("Modeled recovery + write/control per request (ms)")
        axes[0][-1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Fresh offload sensitivity — CPU {cpu:g} MiB; write rates are assumptions", weight="bold")
        fig.text(.05, .015, "LRU spills whenever feasible. StateValue chooses spill/discard using expected savings and CPU replacement cost. Costs do not shift the replay timeline.", fontsize=8)
        fig.tight_layout(rect=(0, .06, 1, .92))
        for ext in ("png", "pdf", "svg"):
            fig.savefig(output / f"offload_sensitivity.{ext}", dpi=180, facecolor=fig.get_facecolor())
        plt.close(fig)


def report(config, runs, output, plots=True):
    output.mkdir(parents=True, exist_ok=False)
    rows = aggregate(runs)
    pairs = paired(rows)
    result = dict(config=config, aggregates=rows, paired=pairs)
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    write_csv(output / "comparison.csv", rows)
    write_csv(output / "paired.csv", pairs)
    primary = [r for r in pairs if r["mode"] == "write_through" and r["policy"] == "statevalue"]
    n = len(primary)
    lines = ["# Offline policy comparison", "", "## Question and scope", "",
             "Does StateValue reduce estimated recovery cost relative to simulated prefix LRU at matched capacities? "
             "This is an independent-prefix simulator, not native vLLM block LRU or a live latency/goodput measurement.", "",
             "## Frozen setup", "", f"Raw run: `{config['raw_run']}`. Source/code hashes, source-disjoint folds, frozen requests and fitted fold models are preserved there.", "",
             f"{config['folds']} source-session folds; arrival-layout seeds {config['layout_seeds']}; fixed prefix lengths {config['prefix_lengths']}. "
             f"Session starts are aligned into {config['arrival_window_s']:g}s; within-session waits and active intervals are unchanged. "
             "Each eligible segment gets an independent fixed prefix. Histories are only earlier completed same-session command-template gaps.", "",
             "GPU budgets are fixed before policy execution, starting at the maximum active footprint across layouts/folds. "
             "The final budget holds all contexts and eliminates capacity evictions. Fixed TTL still expires idle prefixes. CPU budgets are enforced with CPU LRU. "
             "The current incoming prefix and all active prefixes are protected. Final contexts are not removed using future knowledge.", "",
             "## Primary: common CPU admission", "",
             "All policies write through to the CPU tier at idle completion, when a prefix fits. GPU eviction preserves an existing CPU copy, "
             "or discards if none remains. With zero control overhead and measured restoration cheaper than recomputation, "
             "policy differences concern GPU victim order and TTL expiry. CPU-write cost is excluded, so this compares recovery costs only.", "",
             f"Across {n} matched budget/layout settings, StateValue improves in {sum(r['saving_ms'] > 1e-9 for r in primary)}, "
             f"worsens in {sum(r['saving_ms'] < -1e-9 for r in primary)}, and ties in {sum(abs(r['saving_ms']) <= 1e-9 for r in primary)}. "
             "These settings are correlated; counts are descriptive, not independent trials or statistical significance.", "",
             "| CPU MiB | GPU MiB | LRU recovery ms/return | StateValue ms/return | Saving % (mean over layouts) |", "|---:|---:|---:|---:|---:|"]
    grouped = defaultdict(list)
    for row in primary:
        grouped[(row["cpu_mib"], row["gpu_mib"])].append(row)
    for (cpu, gpu), group in sorted(grouped.items()):
        lines.append(f"| {cpu:g} | {gpu:g} | {statistics.mean(r['lru_ms'] for r in group):.3f} | "
                     f"{statistics.mean(r['policy_ms'] for r in group):.3f} | {statistics.mean(r['saving_percent'] for r in group):+.2f} |")
    tight = min(r["gpu_mib"] for r in rows)
    lru_tight = [r for r in rows if r["mode"] == "write_through" and r["policy"] == "lru" and r["gpu_mib"] == tight]
    lines += ["", "Positive saving favors StateValue. Negative settings are retained. `comparison.csv` also reports return-path rates and eviction counts.", "",
              f"At the tightest feasible GPU capacity, {tight:g} MiB, LRU's average return GPU-hit rate is "
              f"{100 * statistics.mean(r['gpu_hit_rate'] for r in lru_tight):.3f}%. "
              "This workload has very little headroom for better recovery decisions. Eviction counts alone do not imply pressure on states that actually return. "
              "The result is a boundary case: better held-out probability scores do not automatically improve placement. "
              "It does not establish performance on workloads with many simultaneously waiting agents.", "",
              "## Fresh offload: assumed-cost sensitivity", "",
              f"Write rates {config['write_rates_ms_per_mib']} ms/MiB are explicit unmeasured assumptions; zero is an optimistic bound. "
              "Both start with no CPU copies and use the same CPU LRU and budgets. LRU always spills a GPU victim if it fits the CPU tier. "
              "StateValue can discard when the write and estimated CPU replacement cost exceed expected recovery savings. "
              "This comparison changes both GPU victim ordering and offload admission. It is not a pure victim-order ablation.", "",
              "The sensitivity metric includes all requests, compulsory misses, charged writes and configured control costs. "
              "The primary metric excludes compulsory first accesses and measures return recovery only. Never mix these two denominators.", "",
              "## Interpretation limits", "",
              "- Small retrospective source-session cross-validation, not chronological/user-held-out validation or a new independent dataset.",
              "- Prefix sizes, independence and session overlap are constructed; original prompts, shared blocks and context growth are not replayed.",
              "- Recovery values are A6000 path TTFT medians with a 16-token suffix and 32 output tokens; CPU writes are not measured by that profile.",
              "- Active durations and the arrival timeline are fixed. Modeled costs do not delay requests; queueing, transfer bandwidth, interference and goodput are not simulated.",
              "- A fixed-horizon greedy value score can lose to LRU; no optimality or superiority is assumed.",
              "- Arrival-layout ranges are sensitivity ranges, not confidence intervals. Repeated layouts reuse the same source sessions.", "",
              "## Artifacts", "", "`results.json`, `comparison.csv`, `paired.csv`, and PNG/PDF/SVG figures. "
              "Raw events, per-fold metrics, models and complete runtime snapshots are under the recorded raw run. "
              "See the simulation section of the policy guide for reproduction.", ""]
    (output / "README.md").write_text("\n".join(lines))
    if plots:
        figures(rows, output)
    return result


def main():
    parser = argparse.ArgumentParser(description="Render figures from an existing offline comparison; no simulation rerun.")
    parser.add_argument("report", type=Path, help="Directory containing results.json")
    args = parser.parse_args()
    result = json.loads((args.report / "results.json").read_text())
    figures(result["aggregates"], args.report)


if __name__ == "__main__":
    main()
