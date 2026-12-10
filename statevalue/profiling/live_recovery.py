"""Validate and summarize the controlled live CPU restoration sweep."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median, mean

from statevalue.cache.cpu_tier import transfer_stats
from statevalue.profiling.live_interleaved import dump_csv, p95
from statevalue.workloads.trace import file_sha256


def report(run, output):
    config = json.loads((run / "config.json").read_text())
    status = json.loads((run / "summary.json").read_text())
    with (run / "requests.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if not status["passed"] or config["kind"] != "live_partial_cpu_recovery_sweep":
        raise ValueError("A complete recovery sweep is required")
    amounts = config["target_cpu_tokens"]
    prefix = config["recovery_prefix_tokens"]
    seen = set()
    measured = {}
    for row in rows:
        key = (row["stage"], int(row["repeat"]), int(row["target_cpu_tokens"]))
        stage, repeat, amount = key
        rounds = {"measurement": config["repeats"], "warmup": config["excluded_warmup_rounds"]}
        assert amount in amounts and stage in rounds and 0 <= repeat < rounds[stage]
        assert key not in seen
        seen.add(key)
        assert int(row["gpu_hit_tokens"]) == prefix-amount and int(row["cpu_restore_tokens"]) == amount
        assert int(row["computed_prefill_tokens"]) == 16 and int(row["output_tokens"]) == 32
        assert int(row["preemptions"]) == 0 and int(row["invalidated_blocks"]) * 16 == amount
        logs = (run / "cpu-requests" / (row["label"] + ".log")).read_text()
        assert transfer_stats(logs)["restore_tokens"] == amount
        primer = (run / "cpu-requests" / (row["label"] + "-prime.log")).read_text()
        assert transfer_stats(primer)["store_tokens"] >= prefix
        if stage == "measurement":
            measured[repeat, amount] = row
    assert len(seen) == len(amounts) * sum(rounds.values())
    assert len(measured) == status["measurement_requests"] and len(rows) == status["primer_requests"]
    for name, sha in config["sources"].items():
        assert file_sha256(run / "source" / name) == sha, name
    for path, sha in config["inputs"].items():
        assert file_sha256(Path(path)) == sha, path
    pairs = []
    for (repeat, amount), row in sorted(measured.items()):
        control = measured[repeat, 0]
        value = lambda key: float(row[key])
        ttft = value("ttft_ms")
        prefill = value("prefill_scheduled_ms")
        resolved = value("lookup_resolved_ms")
        lookup = value("lookup_start_ms")
        assert 0 <= lookup <= resolved <= prefill <= ttft
        restore_wait = None
        if amount:
            allocated, ready = value("restore_allocated_ms"), value("restore_ready_ms")
            assert resolved <= allocated <= ready <= prefill
            restore_wait = ready - allocated
        pairs.append(dict(repeat=repeat, cpu_tokens=amount, ttft_ms=ttft,
                          ttft_extra_ms=ttft-float(control["ttft_ms"]),
                          lookup_ms=resolved-lookup, restore_alloc_to_ready_ms=restore_wait,
                          prefill_at_ms=prefill, prefill_to_first_token_ms=ttft-prefill,
                          cpu_restore_server_ms=value("cpu_restore_server_ms")))
    metrics = []
    for amount in amounts:
        group = [r for r in pairs if r["cpu_tokens"] == amount]
        metrics.append(dict(cpu_tokens=amount, samples=len(group),
                            mean_ttft_ms=mean(r["ttft_ms"] for r in group),
                            median_ttft_ms=median(r["ttft_ms"] for r in group),
                            p95_ttft_ms=p95([r["ttft_ms"] for r in group]),
                            paired_median_extra_ttft_ms=median(r["ttft_extra_ms"] for r in group),
                            median_lookup_ms=median(r["lookup_ms"] for r in group),
                            median_restore_alloc_to_ready_ms=median(r["restore_alloc_to_ready_ms"] for r in group) if amount else None,
                            median_prefill_at_ms=median(r["prefill_at_ms"] for r in group),
                            median_prefill_to_first_token_ms=median(r["prefill_to_first_token_ms"] for r in group),
                            median_restore_server_ms=median(r["cpu_restore_server_ms"] for r in group)))
    measured_log = run.with_suffix(".log").read_text().split("STAGE_BEGIN measurement", 1)[1]
    validation = dict(passed=True, measurements=len(measured), excluded_warmups=len(seen)-len(measured),
                      primers_verified=len(rows), token_counts_verified=True, zero_preemptions=True,
                      measurement_jit_warnings=measured_log.count("kernel JIT compilation during inference"))
    output.mkdir(parents=True, exist_ok=False)
    dump_csv(output / "metrics.csv", metrics)
    dump_csv(output / "paired.csv", pairs)
    dump_csv(output / "requests.csv", rows)
    (output / "results.json").write_text(json.dumps(dict(config=config, validation=validation, metrics=metrics), indent=2)+"\n")
    figures(metrics, pairs, output)
    return validation


def figures(metrics, pairs, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (latency, phase) = plt.subplots(1, 2, figsize=(10, 3.7), facecolor="#F7F8FA")
    amounts = [r["cpu_tokens"] for r in metrics]
    positions = range(len(amounts))
    for i, amount in enumerate(amounts):
        group = [r["ttft_extra_ms"] for r in pairs if r["cpu_tokens"] == amount]
        latency.scatter([i]*len(group), group, color="#0A7E80", alpha=.28, s=12)
    latency.plot(positions, [r["paired_median_extra_ttft_ms"] for r in metrics],
                 "o-", color="#142536", label="Paired median")
    latency.axhline(0, color="#9CAAB4", linewidth=.8)
    latency.legend(frameon=False)
    phase.plot(list(positions)[1:], [r["median_restore_alloc_to_ready_ms"] for r in metrics[1:]],
               "o-", color="#0A7E80", label="Allocation to restore ready")
    phase.plot(list(positions)[1:], [r["median_restore_server_ms"] for r in metrics[1:]],
               "s--", color="#142536", label="LMCache server log")
    phase.legend(frameon=False)
    latency.set_ylabel("TTFT difference vs full GPU reuse (ms)")
    phase.set_ylabel("Measured interval (ms)")
    for ax in (latency, phase):
        ax.set_facecolor("#F7F8FA")
        ax.set_xticks(positions, [str(a) for a in amounts])
        ax.set_xlabel("Prefix tokens restored from CPU")
        ax.grid(axis="y", alpha=.15)
        for spine in ("right", "top"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    for extension in ("pdf", "png"):
        fig.savefig(output / f"recovery_cost_sweep.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.run, args.output), indent=2))


if __name__ == "__main__":
    main()
