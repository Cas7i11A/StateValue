"""Core poster figure: return-prediction quality vs. placement and latency relative to LRU.

Each run is paired internally (same sessions, both orders, LRU in the same run).
With several runs, paired differences are pooled across runs and restore counts
are averaged per run.
"""
import argparse
import csv
import json
import random
import statistics
from pathlib import Path

ORACLE_ARMS = {"statevalue_oracle_no_end": "ε = 0", "statevalue_oracle_eps10": "ε = 0.1",
               "statevalue_oracle_eps20": "ε = 0.2", "statevalue_oracle_eps30": "ε = 0.3"}
FITTED = "statevalue"


def load(path):
    rows = [r for r in csv.DictReader(path.open()) if r["stage"] == "measurement" and r["role"] == "return"]
    return {a: {(r["seed"], r["pair_round"], r["sequence"]): r for r in rows if r["policy"] == a}
            for a in {r["policy"] for r in rows}}


def summarize(runs, policy):
    diffs, cohorts, avoided = [], {}, []
    for index, arms in enumerate(runs):
        ref, alt = arms["lru"], arms[policy]
        for k in ref:
            d = float(alt[k]["ttft_ms"]) - float(ref[k]["ttft_ms"])
            diffs.append(-d)  # positive = saved vs LRU
            cohorts.setdefault((index, k[0]), []).append(-d)
        avoided.append(sum(int(ref[k]["cpu_restore_tokens"]) > 0 for k in ref)
                       - sum(int(alt[k]["cpu_restore_tokens"]) > 0 for k in ref))
    random.seed(0)
    boot = sorted(statistics.mean(random.choices(diffs, k=len(diffs))) for _ in range(5000))
    return dict(saved_ms=statistics.mean(diffs), lo=boot[125], hi=boot[-126], n=len(diffs),
                cohorts=[statistics.mean(v) for v in cohorts.values()],
                restores_avoided=statistics.mean(avoided), restores_avoided_runs=avoided)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, nargs="+", required=True)
    parser.add_argument("--auc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bare", action="store_true", help="omit the title and footnote (the poster supplies them)")
    args = parser.parse_args()
    runs = [load(p) for p in args.requests]
    aucs = json.loads(args.auc.read_text())
    policies = [p for p in (FITTED, *ORACLE_ARMS) if all(p in r for r in runs)]
    points = {p: dict(summarize(runs, p), auc=aucs[p]["auc"]) for p in policies}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "core_figure_data.json").write_text(
        json.dumps(dict(runs=[str(p) for p in args.requests], points=points), indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, body, teal, orange, paper = "#14213D", "#3F4A5C", "#0B7A7A", "#B5581A", "#F7F7F4"
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.edgecolor": body,
                         "text.color": ink, "axes.labelcolor": ink, "xtick.color": body, "ytick.color": body})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.patch.set_facecolor(paper)
    oracle = sorted((p for p in ORACLE_ARMS if p in points), key=lambda p: points[p]["auc"])
    for ax in (left, right):
        ax.set_facecolor(paper)
        ax.axhline(0, color=body, lw=1.2, ls="--")
        ax.set_xlim(0.6, 1.03)
        ax.set_xlabel("Return-prediction quality (ranking AUC of p)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # (a) Placement: CPU restores avoided vs. LRU.
    left.plot([points[p]["auc"] for p in oracle], [points[p]["restores_avoided"] for p in oracle],
              color=teal, lw=2.2, marker="o", ms=10, zorder=3)
    offsets = {"statevalue_oracle_no_end": ((0, 14), "center"), "statevalue_oracle_eps10": ((0, -28), "center"),
               "statevalue_oracle_eps20": ((-14, -4), "right"), "statevalue_oracle_eps30": ((0, -28), "center")}
    for p in oracle:
        offset, align = offsets[p]
        left.annotate(ORACLE_ARMS[p], (points[p]["auc"], points[p]["restores_avoided"]),
                      textcoords="offset points", xytext=offset, ha=align, fontsize=11.5, color=teal)
    if FITTED in points:
        f = points[FITTED]
        left.plot(f["auc"], f["restores_avoided"], "D", ms=11, color=orange, zorder=3)
        left.annotate("Fitted StateValue", (f["auc"], f["restores_avoided"]), textcoords="offset points",
                      xytext=(14, -4), ha="left", fontsize=11.5, color=orange, fontweight="bold")
    left.text(0.86, -0.4, "Native LRU", color=body, fontsize=11.5, va="top")
    values = [points[p]["restores_avoided"] for p in points]
    left.set_ylim(min(values + [0]) - 3, max(values) + 4)
    left.set_ylabel("CPU restores avoided vs. LRU\n(of 192 returns)")
    left.set_title("(a) Cache placement", loc="left", fontsize=14)

    # (b) Latency: return TTFT saved vs. LRU, with request-level CI and cohort means.
    right.plot([points[p]["auc"] for p in oracle], [points[p]["saved_ms"] for p in oracle],
               color=teal, lw=2.2, zorder=2)
    for p in points:
        d = points[p]; color = orange if p == FITTED else teal
        right.errorbar(d["auc"], d["saved_ms"], yerr=[[d["saved_ms"] - d["lo"]], [d["hi"] - d["saved_ms"]]],
                       fmt="D" if p == FITTED else "o", ms=10, color=color, ecolor=color,
                       elinewidth=1.4, capsize=5, zorder=3)
        right.scatter([d["auc"] + 0.008] * len(d["cohorts"]), d["cohorts"], s=20, color=color, alpha=0.45, zorder=2)
    right.text(0.80, -0.05, "Native LRU", color=body, fontsize=11.5, va="top")
    right.set_ylabel("Return TTFT saved vs. LRU (ms, paired)")
    right.set_title("(b) Served latency", loc="left", fontsize=14)

    if args.bare:
        fig.tight_layout()
    else:
        fig.suptitle("Same eviction rule; only the return probability changes", x=0.01, ha="left",
                     fontsize=15, fontweight="bold")
        note = (f"Held-out Sep 5, 48 sessions, {len(runs)} run(s) × 3 cohorts × 2 orders. "
                "ε: share of oracle labels flipped. (b) bars: 95% bootstrap CI over matched returns; dots: cohort means.")
        fig.text(0.01, 0.01, note, fontsize=9.5, color=body)
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    for ext in ("pdf", "png", "svg"):
        fig.savefig(args.output / f"core_figure.{ext}", dpi=300, facecolor=paper)
    for p, d in points.items():
        print(f"{p:28s} AUC={d['auc']:.3f} saved={d['saved_ms']:+.2f} ms [{d['lo']:+.2f},{d['hi']:+.2f}] "
              f"restores avoided={d['restores_avoided']:+.1f} {d['restores_avoided_runs']}")


if __name__ == "__main__":
    main()
