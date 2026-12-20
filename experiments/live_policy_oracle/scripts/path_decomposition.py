"""Split each policy's paired return-TTFT saving vs. LRU by cache path transition.

A return "misses" when its prefix is not fully on GPU (CPU restore, or recompute
without a CPU tier). For every matched return (seed, order, sequence), the
policy-minus-LRU TTFT difference falls into one of four groups:

  miss -> hit   the policy kept a prefix that LRU evicted
  hit -> miss   the policy evicted a prefix that LRU kept
  same path     both hit or both miss: same cache path, so the difference is timing noise
                (plus any residual effect of policy overhead)

The saving (LRU minus policy, positive = faster) over all returns is exactly the sum
of the per-group contributions, each divided by the number of returns.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path


def miss(row):
    return int(row["gpu_hit_tokens"]) < int(row["prefix_tokens"])


def decompose(requests_csv):
    rows = [r for r in csv.DictReader(requests_csv.open()) if r["stage"] == "measurement" and r["role"] == "return"]
    arms = {}
    for r in rows:
        arms.setdefault(r["policy"], {})[(r["seed"], r["pair_round"], r["sequence"])] = r
    lru = arms.pop("lru")
    hit = [float(r["ttft_ms"]) for r in lru.values() if not miss(r)]
    missed = [float(r["ttft_ms"]) for r in lru.values() if miss(r)]
    n = len(lru)
    out = []
    for policy, alt in sorted(arms.items()):
        groups = {"miss_to_hit": [], "hit_to_miss": [], "same_path": []}
        for key, ref in lru.items():
            saving = float(ref["ttft_ms"]) - float(alt[key]["ttft_ms"])
            before, after = miss(ref), miss(alt[key])
            group = "miss_to_hit" if before and not after else "hit_to_miss" if after and not before else "same_path"
            groups[group].append(saving)
        out.append(dict(
            policy=policy, returns=n,
            misses_lru=sum(miss(r) for r in lru.values()), misses_policy=sum(miss(r) for r in alt.values()),
            miss_to_hit=len(groups["miss_to_hit"]), hit_to_miss=len(groups["hit_to_miss"]),
            saving_per_miss_to_hit_ms=statistics.mean(groups["miss_to_hit"]) if groups["miss_to_hit"] else None,
            loss_per_hit_to_miss_ms=-statistics.mean(groups["hit_to_miss"]) if groups["hit_to_miss"] else None,
            path_change_saving_ms=(sum(groups["miss_to_hit"]) + sum(groups["hit_to_miss"])) / n,
            same_path_saving_ms=sum(groups["same_path"]) / n,
            total_saving_ms=sum(sum(v) for v in groups.values()) / n,
        ))
    lru_summary = dict(hit_mean_ms=statistics.mean(hit), miss_mean_ms=statistics.mean(missed),
                       miss_penalty_ms=statistics.mean(missed) - statistics.mean(hit))
    return lru_summary, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "REQUESTS_CSV"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table, lru_rows = [], []
    for label, path in args.run:
        lru_summary, rows = decompose(Path(path))
        lru_rows.append(dict(run=label, **lru_summary))
        table += [dict(run=label, **r) for r in rows]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "path_decomposition.json").write_text(json.dumps(dict(lru=lru_rows, policies=table), indent=2) + "\n")
    with (args.output / "path_decomposition.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    fmt = lambda v: "—" if v is None else f"{v:+.2f}" if isinstance(v, float) else str(v)
    lines = ["| Run | Policy | Misses LRU → policy | Miss→hit | Hit→miss | Path-change saving (ms) "
             "| Same-path difference (ms) | Total saving (ms) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        lines.append(f"| {r['run']} | {r['policy']} | {r['misses_lru']} → {r['misses_policy']} | {r['miss_to_hit']} "
                     f"| {r['hit_to_miss']} | {fmt(r['path_change_saving_ms'])} | {fmt(r['same_path_saving_ms'])} "
                     f"| {fmt(r['total_saving_ms'])} |")
    lines += ["", "| Run | LRU GPU-hit mean (ms) | LRU miss mean (ms) | Miss penalty (ms) |", "|---|---:|---:|---:|"]
    lines += [f"| {r['run']} | {r['hit_mean_ms']:.1f} | {r['miss_mean_ms']:.1f} | {r['miss_penalty_ms']:.1f} |"
              for r in lru_rows]
    (args.output / "path_decomposition.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
