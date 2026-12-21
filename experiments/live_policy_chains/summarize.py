"""Compare each live whole-chain run with the offline prediction recorded before it.

Usage: python experiments/live_policy_chains/summarize.py REPORT_DIR [REPORT_DIR ...]
REPORT_DIR is a report written by statevalue.profiling.live_interleaved (results.json).
The prediction comes from experiments/policy_iteration/results/screen-chain-test_std.json
(screen.py test_std --chains);
placement is exact, so live misses should be twice the simulated ones (two rounds).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCREEN_NAMES = {"lru": "lru", "statevalue": "statevalue", "statevalue_seq": "live_statevalue_seq"}


def predicted(day, tier):
    rows = json.loads((ROOT / "experiments/policy_iteration/results/screen-chain-test_std.json").read_text())["rows"]
    out = defaultdict(lambda: dict(misses=0, est_ms=0.0, returns=0))
    for r in rows:
        if r["day"] == day and r["tier"] == tier:
            p = out[r["policy"]]
            p["misses"] += r["misses"]; p["est_ms"] += r["est_ms"]; p["returns"] += r["returns"]
    return out


def main(dirs):
    for d in dirs:
        result = json.loads((Path(d) / "results.json").read_text())
        config = result["config"]
        tier = config["cpu_cache_mode"] != "none"
        # The held-out trace is the first trace input after the plan, model and costs.
        day = Path(next(p for p in config["inputs"] if "/traces/2026-09-0" in p)).name[:10]
        pred = predicted(day, tier)
        base = next(m for m in result["metrics"] if m["policy"] == "lru")
        pred_base = pred["lru"]["est_ms"] / pred["lru"]["returns"]
        print(f"== {d} ({day}, tier {'on' if tier else 'off'})")
        print(f"{'policy':16s} {'live TTFT':>10s} {'vs LRU':>8s} {'pred vs LRU':>11s} {'live misses':>11s} {'2x sim':>7s}")
        for m in result["metrics"]:
            p = pred[SCREEN_NAMES.get(m["policy"], m["policy"])]
            if not p["returns"]:
                continue
            print(f"{m['policy']:16s} {m['return_ttft_mean_ms']:10.2f} "
                  f"{(m['return_ttft_mean_ms'] / base['return_ttft_mean_ms'] - 1) * 100:+7.2f}% "
                  f"{(p['est_ms'] / p['returns'] / pred_base - 1) * 100:+10.2f}% "
                  f"{m['returning_requests_with_prefix_miss']:11d} {2 * p['misses']:7d}")
        by = defaultdict(list)
        for row in result["paired"]:
            by[row["policy"]].append(row["ttft_mean_saving_ms"])
        for policy, savings in by.items():
            print(f"  paired vs LRU, {policy}: {sum(x > 0 for x in savings)}/{len(savings)} cohort rounds faster, "
                  f"mean saving {sum(savings) / len(savings):+.2f} ms")


if __name__ == "__main__":
    main(sys.argv[1:])
