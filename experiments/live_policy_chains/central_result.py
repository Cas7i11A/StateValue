"""Central result: the whole-chain live test (paper Table "live" and Figure "eval" a, b).

Regenerates, from the machine-readable reports, mean TTFT after tool calls per day and over both
days for LRU, the horizon forecast (`statevalue`) and StateValue (`statevalue_seq`) without the CPU
tier, the session-level 95% bootstrap interval (5,000 draws, seed 0), the paired replays faster
than LRU, the recovery path of each return, the block replay's prediction, and, with --tier-on,
the miss counts with the 4 GiB CPU tier.

Usage (from the repository root, any Python 3.9+, no GPU):
  python experiments/live_policy_chains/central_result.py            # the committed reports
  python experiments/live_policy_chains/central_result.py --check    # and compare with the paper
  python experiments/live_policy_chains/central_result.py --tier-off DIR_SEP04 DIR_SEP05 \
      [--tier-on DIR_SEP04 DIR_SEP05]                                 # reports of a rerun
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/live_policy_chains"
PREDICTION = ROOT / "experiments/policy_iteration/results/screen-chain-test_std.json"
NAMES = {"lru": "LRU", "statevalue": "Horizon forecast", "statevalue_seq": "StateValue"}
SCREEN = {"lru": "lru", "statevalue": "statevalue", "statevalue_seq": "live_statevalue_seq"}
DRAWS = 5000
# Values printed in the paper (rounded); --check compares the committed reports with them.
PAPER = {
    "lru_ms": (64.8, 48.0, 55.0),
    "statevalue": dict(change=(-2.3, -2.5, -2.4), ci=(-6.8, 1.2), faster=10, predicted=-3.7),
    "statevalue_seq": dict(change=(-10.1, -7.8, -8.9), ci=(-12.9, -5.6), faster=12, predicted=-12.3),
    "misses": {"lru": (918, 856), "statevalue": (822, 740), "statevalue_seq": (752, 734)},
}


def load(report):
    """Matched measured returns of one report: TTFT and recovery path per policy, and their sessions."""
    ttft, path, session = defaultdict(dict), defaultdict(Counter), {}
    with open(Path(report) / "requests.csv") as stream:
        for r in csv.DictReader(stream):
            if r["stage"] != "measurement" or r["role"] != "return":
                continue
            key = (str(report), r["seed"], r["pair_round"], int(r["sequence"]))
            ttft[r["policy"]][key] = float(r["ttft_ms"])
            session[key] = (str(report), r["seed"], r["context"])
            hit, prefix = int(r["gpu_hit_tokens"]), int(r["prefix_tokens"])
            path[r["policy"]]["full GPU hit" if hit >= prefix else "recompute" if hit == 0 else "partial"] += 1
    pairs = defaultdict(list)
    with open(Path(report) / "paired.csv") as stream:
        for r in csv.DictReader(stream):
            pairs[r["policy"]].append(-float(r["ttft_mean_saving_percent"]))
    return ttft, path, session, pairs


def change(ref, alt, session):
    """Pooled change vs LRU (%) and its 95% interval when whole sessions are resampled."""
    sums = defaultdict(lambda: [0.0, 0.0])
    for key in ref:  # sessions in first-appearance order, so the draws are reproducible
        sums[session[key]][0] += ref[key]
        sums[session[key]][1] += alt[key]
    sessions = list(sums)
    rng = random.Random(0)
    draws = []
    for _ in range(DRAWS):
        chosen = rng.choices(sessions, k=len(sessions))
        a = sum(sums[s][0] for s in chosen)
        draws.append(100 * (sum(sums[s][1] for s in chosen) - a) / a)
    draws.sort()
    a = sum(v[0] for v in sums.values())
    return 100 * (sum(v[1] for v in sums.values()) - a) / a, draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]


def predicted():
    """The block replay's estimate for the held-out cohorts without the tier, recorded before the live test."""
    total = defaultdict(float)
    for r in json.loads(PREDICTION.read_text())["rows"]:
        if not r["tier"]:
            total[r["policy"]] += r["est_ms"]
    return {p: 100 * (total[s] / total["lru"] - 1) for p, s in SCREEN.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier-off", nargs=2, metavar=("SEP04", "SEP05"),
                    default=[HERE / "sep04_tier_off", HERE / "sep05_tier_off"])
    ap.add_argument("--tier-on", nargs=2, metavar=("SEP04", "SEP05"),
                    default=[HERE / "sep04_tier_on", HERE / "sep05_tier_on"])
    ap.add_argument("--check", action="store_true", help="compare with the values printed in the paper")
    args = ap.parse_args()

    days = [load(d) for d in args.tier_off]
    pooled = [defaultdict(dict), defaultdict(Counter), {}, defaultdict(list)]
    for ttft, path, session, pairs in days:
        for p in ttft:
            pooled[0][p].update(ttft[p])
            pooled[1][p].update(path[p])
            pooled[3][p] += pairs[p]
        pooled[2].update(session)
    pred = predicted()
    got = {"lru_ms": tuple(sum(d[0]["lru"].values()) / len(d[0]["lru"]) for d in days + [pooled])}

    print("Whole-chain live test without the CPU tier: mean TTFT after tool calls")
    print(f"{'':18s} {'Sep 4':>8s} {'Sep 5':>8s} {'Both':>8s} {'95% interval':>16s} {'Faster':>7s} {'Predicted':>9s}")
    print(f"{'LRU (ms)':18s} " + " ".join(f"{v:8.1f}" for v in got["lru_ms"]))
    for p in ("statevalue", "statevalue_seq"):
        per_day = [change(d[0]["lru"], d[0][p], d[2])[0] for d in days]
        both, lo, hi = change(pooled[0]["lru"], pooled[0][p], pooled[2])
        faster = sum(v < 0 for v in pooled[3][p])
        got[p] = dict(change=(*per_day, both), ci=(lo, hi), faster=faster, predicted=pred[p])
        print(f"{NAMES[p] + ' (%)':18s} " + " ".join(f"{v:+8.1f}" for v in got[p]["change"])
              + f"   [{lo:+5.1f}, {hi:+5.1f}] {faster:4d}/{len(pooled[3][p])} {pred[p]:+9.1f}")
    for p in ("statevalue", "statevalue_seq"):
        print(f"  {NAMES[p]}: paired replays {min(pooled[3][p]):+.1f} to {max(pooled[3][p]):+.1f}%")
    print("Recovery path of returns (share of returns, %):")
    for p in ("lru", "statevalue", "statevalue_seq"):
        n = sum(pooled[1][p].values())
        print(f"  {NAMES[p]:18s} " + ", ".join(f"{k} {100 * pooled[1][p][k] / n:.1f}"
                                              for k in ("full GPU hit", "partial", "recompute")) + f"  (n={n})")
    got["misses"] = {}
    if all((Path(d) / "results.json").exists() for d in args.tier_on):
        print("With the 4 GiB CPU tier: returns not served fully from the GPU (Sep 4 / Sep 5)")
        metrics = [{m["policy"]: m for m in json.loads((Path(d) / "results.json").read_text())["metrics"]}
                   for d in args.tier_on]
        for p in ("lru", "statevalue", "statevalue_seq"):
            got["misses"][p] = tuple(m[p]["returning_requests_with_prefix_miss"] for m in metrics)
            print(f"  {NAMES[p]:18s} {got['misses'][p][0]:5d} / {got['misses'][p][1]:5d}")

    if args.check:
        problems = []
        close = lambda a, b: abs(a - b) <= 0.051 + 1e-9  # noqa: E731 (the paper rounds to one decimal)
        if not all(close(a, b) for a, b in zip(got["lru_ms"], PAPER["lru_ms"])):
            problems.append(f"LRU {got['lru_ms']}")
        for p in ("statevalue", "statevalue_seq"):
            want, have = PAPER[p], got[p]
            if not (all(close(a, b) for a, b in zip(have["change"], want["change"]))
                    and all(close(a, b) for a, b in zip(have["ci"], want["ci"]))
                    and have["faster"] == want["faster"] and close(have["predicted"], want["predicted"])):
                problems.append(f"{p} {have}")
        if got["misses"] and got["misses"] != PAPER["misses"]:
            problems.append(f"misses {got['misses']}")
        print("CHECK", "FAILED: " + "; ".join(problems) if problems else "OK: matches the paper")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
