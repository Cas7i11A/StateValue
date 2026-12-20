"""Summarize verified, warmed recovery-path samples without dropping outliers."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import statistics

from statevalue.cache.actions import assess
from statevalue.workloads.replay import percentile
from statevalue.workloads.trace import file_sha256


def describe(samples):
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("Missing, nonfinite or nonpositive timing")
    return dict(n=len(samples), median_ms=statistics.median(samples),
                q1_ms=percentile(samples, .25), q3_ms=percentile(samples, .75),
                p90_ms=percentile(samples, .9), min_ms=min(samples), max_ms=max(samples),
                mean_ms=statistics.mean(samples),
                stdev_ms=statistics.stdev(samples) if len(samples) > 1 else None)


def summarize(run):
    config = json.loads((run / "config.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    if config["kind"] != "recovery_cost_profile" or not summary["passed"]:
        raise ValueError("Require a fully accepted profiling run")
    if set(config["actions"]) != {"retain", "offload", "discard"}:
        raise ValueError("Require all three recovery paths")
    rows = summary["trials"]
    observed = Counter((r["stage"], r["prefix_tokens"], r["action"]) for r in rows)
    expected = {(stage, length, action): count for stage, count in
                (("warmup", config["warmup_repeats"]), ("measurement", config["repeats"]))
                for length in config["prefix_lengths"] for action in config["actions"]}
    if dict(observed) != expected:
        raise ValueError("Incomplete or duplicated condition counts")
    for row in rows:
        if (not row["acceptance"]["passed"] or not assess(row["action"], row["measured"],
                row["prefix_tokens"], row["prefix_tokens"] + 16)["passed"]):
            raise ValueError("Unverified cache path")
        if not (0 < row["ttft_s"] <= row["latency_s"] < float("inf")):
            raise ValueError("Invalid request timing")
    inputs_file = run / "profile-inputs.json"
    if file_sha256(inputs_file) != config["profile_inputs_sha256"]:
        raise ValueError("Frozen inputs changed")
    measured = [r for r in rows if r["stage"] == "measurement"]
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    request_count = sum(e["event"] == "request_complete" for e in events)
    if request_count != 2 * len(rows) or any(e["event"] == "run_failed" for e in events):
        raise ValueError("Incomplete requests")
    records, effects = [], []
    for length in sorted(config["prefix_lengths"]):
        payload_mib = length * config["model"]["kv_bytes_per_token"] / 2**20
        for action in config["actions"]:
            group = [r for r in measured if r["prefix_tokens"] == length and r["action"] == action]
            records.append(dict(prefix_tokens=length, action=action, kv_payload_mib=payload_mib,
                                ttft=describe([r["ttft_s"] * 1000 for r in group]),
                                request_latency=describe([r["latency_s"] * 1000 for r in group])))
        by_round = {(r["repeat"], r["action"]): r["ttft_s"] * 1000 for r in measured if r["prefix_tokens"] == length}
        effect = dict(prefix_tokens=length, kv_payload_mib=payload_mib)
        for action, name in (("retain", "gpu_reuse"), ("offload", "cpu_restore")):
            samples = [by_round[(i, "discard")] - by_round[(i, action)] for i in range(1, config["repeats"] + 1)]
            # Differences can be negative: do not filter or reuse positive-only timing validation.
            effect[name + "_saved_ms"] = dict(median=statistics.median(samples),
                    q1=percentile(samples, .25), q3=percentile(samples, .75), samples=samples)
            effect[name + "_saved_ms_per_payload_mib"] = statistics.median(samples) / payload_mib
        samples = [by_round[(i, "offload")] - by_round[(i, "retain")] for i in range(1, config["repeats"] + 1)]
        effect["gpu_over_cpu_saved_ms"] = dict(median=statistics.median(samples),
                    q1=percentile(samples, .25), q3=percentile(samples, .75), samples=samples)
        effect["gpu_over_cpu_saved_ms_per_payload_mib"] = statistics.median(samples) / payload_mib
        effects.append(effect)
    log = next((run / "services").glob("vllm-*.log")).read_text(errors="replace")
    capacity = re.search(r"GPU KV cache size:\s*([\d,]+) tokens", log)
    result = dict(kind=config["kind"], run=str(run), passed=True, model=config["model"],
                  versions=config["versions"], gpu_kv_bytes=config["gpu_kv_bytes"],
                  actual_gpu_capacity_tokens=int(capacity[1].replace(",", "")) if capacity else None,
                  cpu_cache_bytes=rows[0]["receipt"]["before"]["storage_manager"]["l1_manager"]["memory_configured_bytes"],
                  samples_per_condition=config["repeats"], warmups_per_condition=config["warmup_repeats"],
                  measured_samples=len(measured), excluded_warmup_samples=len(rows) - len(measured),
                  successful_requests=request_count, measurement_jit_warnings=summary.get("measurement_jit_warnings"),
                  timing_definition=config["timing_definition"], timing_excludes=config["timing_excludes"],
                  scope=config["scope"], started=config["started"], finished=summary["finished"],
                  source_sha256=config["source_sha256"], profile_inputs_sha256=config["profile_inputs_sha256"],
                  statistics=records, paired_effects=effects,
                  limitations=["Single GPU, one model, synthetic fixed prefix per length, no competing requests.",
                    "One server lifetime; ten repeated observations are not ten independent server restarts.",
                    "All paths use the same enabled LMCache connector, including full recompute misses.",
                    "End-to-end first-nonempty-text latency, not isolated kernel or PCIe transfer time.",
                    "Priming, GPU invalidation, CPU clearing and offload storage costs are outside timing.",
                    "Payload MiB excludes allocator overhead and the appended suffix/output blocks.",
                    "No StateValue policy, return-probability prediction, or system-throughput claim.",
                    "No outlier removal; IQR is descriptive dispersion, not a confidence interval."])
    return result, measured


def figures(result, measured, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "text.color": "#142536", "axes.labelcolor": "#142536",
                         "xtick.color": "#142536", "ytick.color": "#142536", "svg.fonttype": "none"})
    styles = {"retain": ("GPU reuse", "#142536", "o"), "offload": ("CPU restore", "#0A7E80", "s"),
              "discard": ("Full recompute", "#7B8FA2", "^")}
    fig, ax = plt.subplots(figsize=(9.2, 4.8), facecolor="#F7F8FA")
    ax.set_facecolor("#FFFFFF")
    for action, (label, color, marker) in styles.items():
        group = [r for r in result["statistics"] if r["action"] == action]
        x = [r["prefix_tokens"] for r in group]
        median = [r["ttft"]["median_ms"] for r in group]
        low = [r["ttft"]["q1_ms"] for r in group]; high = [r["ttft"]["q3_ms"] for r in group]
        ax.plot(x, median, label=label, color=color, marker=marker, linewidth=2.3, markersize=6)
        ax.fill_between(x, low, high, color=color, alpha=.13)
        for length in x:
            samples = [r["ttft_s"] * 1000 for r in measured if r["action"] == action and r["prefix_tokens"] == length]
            offsets = [(i - (len(samples)-1)/2) * 4 for i in range(len(samples))]
            ax.scatter([length+o for o in offsets], samples, color=color, alpha=.32, s=12, linewidths=0)
    ax.set_xticks(sorted(result["model"].get("prefix_lengths", []) or {r["prefix_tokens"] for r in result["statistics"]}))
    ax.set_xlabel("Cached prefix length (tokens)"); ax.set_ylabel("End-to-end TTFT (ms)")
    ax.set_title("Measured TTFT by prefix length and recovery path", loc="left", weight="bold", pad=15)
    ax.set_ylim(bottom=0); ax.grid(axis="y", alpha=.18)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False)
    fig.text(.12, .015, f"Median + IQR; individual dots are all samples. n={result['samples_per_condition']} per condition; "
             f"{result['warmups_per_condition']} warmups excluded.\n{result['model']['name'].split('/')[-1].removesuffix('-Instruct')} FP16 · RTX A6000 · "
             f"{result['gpu_kv_bytes'] / 2**20:.0f} MiB GPU KV · 4 GiB CPU · +16 input / 32 output tokens", fontsize=8.5)
    fig.tight_layout(rect=(0, .09, 1, 1))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"recovery_ttft.{ext}", dpi=220, facecolor=fig.get_facecolor())
    # A wide version keeps labels legible on a 16:9 presentation slide.
    fig.set_size_inches(12.5, 3.5)
    ax.set_title("")
    ax.set_title("", loc="left")
    for item in fig.texts:
        item.set_visible(False)
    fig.subplots_adjust(left=.075, right=.98, top=.97, bottom=.24)
    ax.set_xlim(350, 4750)
    for action in styles:
        last = next(r for r in result["statistics"] if r["action"] == action and r["prefix_tokens"] == max(result["model"].get("prefix_lengths", []) or {r["prefix_tokens"] for r in result["statistics"]}))
        ax.annotate(f"{last['ttft']['median_ms']:.1f} ms", (last["prefix_tokens"], last["ttft"]["median_ms"]),
                    xytext=(10, 2), textcoords="offset points", fontsize=12, color="#142536")
    ax.tick_params(labelsize=12); ax.xaxis.label.set_size(13); ax.yaxis.label.set_size(13)
    fig.savefig(output / "recovery_ttft_slide.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a fresh report directory")
    result, measured = summarize(args.run)
    result["analysis_source_sha256"] = file_sha256(Path(__file__))
    result["hardware_snapshots"] = {name: (args.run / name).read_text() for name in
                                    ("hardware-before.csv", "hardware-after.csv") if (args.run / name).exists()}
    args.output.mkdir(parents=True)
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output / "samples.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["prefix_tokens", "action", "repeat", "ttft_ms", "request_latency_ms", "accepted"])
        writer.writeheader()
        for row in measured:
            writer.writerow(dict(prefix_tokens=row["prefix_tokens"], action=row["action"], repeat=row["repeat"],
                                 ttft_ms=row["ttft_s"] * 1000, request_latency_ms=row["latency_s"] * 1000,
                                 accepted=row["acceptance"]["passed"]))
    md = ["# Recovery-cost profiling", "", "## Purpose", "",
          "Measure how the end-to-end cost of GPU reuse, CPU restoration and full prefix recomputation changes with prefix length. "
          "The measurements provide candidate recovery-cost inputs for future policies; they do not evaluate StateValue.", "",
          "## Method", "", f"Run: `{args.run}`. Model and exact versions are recorded in `results.json`.", "",
          f"Four lengths, three paths, {result['samples_per_condition']} measured repetitions per condition, "
          f"after {result['warmups_per_condition']} excluded warmups per condition. "
          "Cyclically rotated length/path order; one request at a time. All measured and warmup paths are verified using "
          "GPU/CPU hit counters, restored-token logs, prefill counters and fixed token counts. All observations are retained.", "",
          f"{result['measured_samples']} formal samples; {result['excluded_warmup_samples']} excluded warmup samples; "
          f"{result['successful_requests']} successful priming/reuse requests. GPU KV budget: {result['gpu_kv_bytes'] / 2**20:.0f} MiB; CPU: 4 GiB. "
          "Each reuse query appends 16 tokens and generates exactly 32 tokens at seed 42.", "",
          "TTFT starts immediately before the HTTP request and ends at the first nonempty SSE text chunk. "
          "It excludes priming, resets, quiescence polling and service startup. All three paths use the same enabled LMCache connector. "
          "CPU storage/lookup/restore and GPU execution may overlap; no component-level attribution is made.", "",
          "## Results", "", "| Prefix tokens | Path | n | Median TTFT (ms) | IQR (ms) | Min–max (ms) |", "|---:|---|---:|---:|---:|---:|"]
    for row in result["statistics"]:
        t = row["ttft"]
        md.append(f"| {row['prefix_tokens']} | {row['action']} | {t['n']} | {t['median_ms']:.2f} | "
                  f"{t['q1_ms']:.2f}–{t['q3_ms']:.2f} | {t['min_ms']:.2f}–{t['max_ms']:.2f} |")
    md += ["", "## Paired recovery savings", "", "For each length and round, subtract the path's TTFT from full-recompute TTFT. "
           "Negative observations are retained. Medians are descriptive, without significance or generalization claims.", "",
           "| Prefix tokens | Payload MiB | CPU vs recompute saves (ms) | GPU vs recompute saves (ms) | GPU vs CPU saves (ms) |", "|---:|---:|---:|---:|---:|"]
    for row in result["paired_effects"]:
        md.append(f"| {row['prefix_tokens']} | {row['kv_payload_mib']:.1f} | {row['cpu_restore_saved_ms']['median']:.2f} | {row['gpu_reuse_saved_ms']['median']:.2f} | {row['gpu_over_cpu_saved_ms']['median']:.2f} |")
    md += ["", "For a future GPU-versus-CPU retention decision, the relevant returning-request saving is CPU-restore TTFT minus GPU-reuse TTFT. "
           "For a CPU-versus-discard decision, it is recompute TTFT minus CPU-restore TTFT. "
           "The choice of alternative therefore changes the cost term; neither difference alone determines placement without return probability and capacity opportunity costs."]
    md += ["", "## Interpretation limits", ""] + ["- " + s for s in result["limitations"]]
    md += ["", f"Inference-time JIT warnings recorded after warmup: {len(result['measurement_jit_warnings'] or [])}. "
           "This refers only to messages emitted by vLLM's JIT monitor.", "",
           "The figure shows medians, interquartile bands and every measured sample. "
           "A pure transfer cost, total proactive-offload cost, probability-weighted policy value and benefit to competing requests remain unmeasured.", ""]
    (args.output / "README.md").write_text("\n".join(md))
    if not args.no_plots:
        figures(result, measured, args.output)
    print(json.dumps({"accepted": True, "samples": result["measured_samples"], "report": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
