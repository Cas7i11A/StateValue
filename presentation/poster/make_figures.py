"""Poster figures, drawn at print size (96 px per inch on the 36 x 48 in poster).

    python presentation/poster/make_figures.py   # from the repository root, with Matplotlib

Writes fig_gaps, fig_costs, fig_policies, fig_information and fig_tier (.svg and .pdf) plus figures_data.json
next to this file. Every number comes from committed experiment outputs.
"""
import csv
import json
import random
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
OUT = Path(__file__).resolve().parent
# TEAL is a mark colour: the poster's text teal #0B7A7A reads gray as a mark (OKLCH chroma 0.088 < 0.10).
INK, BODY, TEAL, ORANGE, GREY, PAPER = "#14213D", "#3F4A5C", "#00897B", "#B5581A", "#6B7280", "#FFFFFF"

# Every live replay that measures native LRU in the same run, at 256 MiB GPU KV, with at least
# 96 returns per arm. One-cohort diagnostics (32-64 returns) are left out. Policy variants and
# ablations are not drawn; their arms in these runs are ignored.
RUNS = [
    ("Sep 1", "live_policy_heldout_trace", "held-out"),
    ("Sep 2", "live_policy_full_prefix", "held-out"),
    ("Sep 3", "live_policy_final_budget/256mib", "held-out"),
    ("Sep 3", "live_policy_scoring_overhead", "held-out"),
    ("Sep 3", "live_policy_marginal_window/sep03", "held-out"),
    ("Sep 4", "live_policy_heldout_four", "held-out"),
    ("Sep 4", "live_policy_oracle/mainline_sep04", "held-out"),
    ("Sep 5", "live_policy_mean_duration_replication", "held-out"),
    ("Sep 5", "live_policy_marginal_window/sep05", "held-out"),
    ("Sep 5", "live_policy_oracle/sep05_full", "held-out"),
    ("Sep 5", "live_policy_oracle/mainline_sep05", "held-out"),
    ("Sep 5", "live_policy_oracle/noise_sep05", "held-out"),
    ("Sep 5", "live_policy_oracle/noise_sep05_rep2", "held-out"),
    ("Sep 4", "live_policy_adaptive_ttl/sep04_tier_on", "held-out"),
    ("Sep 5", "live_policy_adaptive_ttl/sep05_tier_on", "held-out"),
    ("synthetic", "live_policy_four", "synthetic"),
    ("synthetic", "live_policy_counterbalanced", "synthetic"),
    ("synthetic", "live_policy_mixed", "synthetic"),
    ("synthetic", "live_policy_mixed_retest", "synthetic"),
]
ROWS = [  # (label, policies drawn in this row, colour)
    ("Fixed TTL", ("fixed_ttl",), GREY),
    ("Adaptive TTL", ("adaptive_ttl",), GREY),
    ("Mean-duration", ("mean_duration",), GREY),
    ("StateValue", ("statevalue",), ORANGE),
    ("Known returns", ("statevalue_oracle", "statevalue_oracle_no_end"), TEAL),
]


W = 700  # inside one poster card, in px at 96 px per inch


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22, "axes.edgecolor": BODY,
                         "axes.linewidth": 1.3, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": BODY, "ytick.color": BODY, "xtick.major.width": 1.3,
                         "ytick.major.width": 1.3, "xtick.major.size": 6, "ytick.major.size": 6,
                         "xtick.labelsize": 20, "ytick.labelsize": 20, "svg.fonttype": "path"})


def figure(width_px, height_px):
    fig, ax = plt.subplots(figsize=(width_px / 96, height_px / 96))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", facecolor=PAPER)
    plt.close(fig)


def gaps():
    rows = [r for r in csv.DictReader((EXP / "wait_gap_profile/conditional_rates.csv").open()) if r["horizon_s"] == "10"]
    data = [dict(elapsed_s=float(r["elapsed_s"]), estimate=float(r["estimate"]), low=float(r["cluster_bootstrap_low"]),
                 high=float(r["cluster_bootstrap_high"]), sessions=int(r["risk_sessions"]), gaps=int(r["risk_gaps"]),
                 supported=r["supported"] == "True") for r in rows]
    fig, ax = figure(W, 420)
    x = list(range(len(data)))
    ax.fill_between(x, [d["low"] * 100 for d in data], [d["high"] * 100 for d in data], color=TEAL, alpha=0.15, lw=0)
    ax.plot(x, [d["estimate"] * 100 for d in data], color=TEAL, lw=3, zorder=2)
    for i, d in zip(x, data):
        ax.plot(i, d["estimate"] * 100, "o", ms=10, color=TEAL, mfc=TEAL if d["supported"] else PAPER, mew=2.5, zorder=3)
    ax.set_xticks(x, [f"{d['elapsed_s']:g}" for d in data])
    ax.set_ylim(0, 80)
    ax.set_xlabel("Time already waited (s)", fontsize=22)
    ax.set_ylabel("Return in 10 s (%)", fontsize=22)
    ax.text(len(x) - 1, 72, "open: < 10 sessions at risk", color=BODY, fontsize=20, ha="right")
    fig.tight_layout()
    save(fig, "fig_gaps")
    return data


def costs():
    profile = json.loads((EXP / "recovery_cost_profile/results.json").read_text())
    ttft = {(s["prefix_tokens"], s["action"]): s["ttft"] for s in profile["statistics"]}
    paired = {p["prefix_tokens"]: p for p in profile["paired_effects"]}
    lengths = sorted({n for n, _ in ttft})
    data = dict(lengths=lengths,
                median_ttft_ms={a: [ttft[n, a]["median_ms"] for n in lengths] for a in ("retain", "offload", "discard")},
                keep_vs_offload_ms=[paired[n]["gpu_over_cpu_saved_ms"]["median"] for n in lengths],
                offload_vs_recompute_ms=[paired[n]["cpu_restore_saved_ms"]["median"] for n in lengths],
                keep_vs_recompute_ms=[paired[n]["gpu_reuse_saved_ms"]["median"] for n in lengths])
    fig, ax = figure(W, 440)
    med = data["median_ttft_ms"]
    ax.fill_between(lengths, med["retain"], med["offload"], color=TEAL, alpha=0.18, lw=0)
    ax.fill_between(lengths, med["offload"], med["discard"], color=ORANGE, alpha=0.12, lw=0)
    for action, label, colour in (("discard", "Recompute", ORANGE), ("offload", "Restore from CPU", TEAL),
                                  ("retain", "Keep on GPU", INK)):
        q = [(ttft[n, action]["median_ms"] - ttft[n, action]["q1_ms"], ttft[n, action]["q3_ms"] - ttft[n, action]["median_ms"])
             for n in lengths]
        ax.errorbar(lengths, med[action], yerr=list(zip(*q)), color=colour, lw=3, marker="o", ms=9,
                    elinewidth=1.5, capsize=4, zorder=3, label=label)
    n = lengths[-1]
    ax.annotate("", xy=(n * 0.9, med["offload"][-1] + 2), xytext=(n * 0.9, med["discard"][-1] - 2),
                arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=2))
    ax.text(n * 0.84, 62, f"{data['offload_vs_recompute_ms'][-1]:.0f} ms",
            color=ORANGE, fontsize=22, ha="right", va="center", fontweight="bold")
    ax.annotate(f"{data['keep_vs_offload_ms'][-1]:.0f} ms", xy=(n * 0.97, (med["retain"][-1] + med["offload"][-1]) / 2),
                xytext=(n * 0.55, 4), color=TEAL, fontsize=22, ha="right", va="center", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=1.5))
    ax.legend(loc="upper left", frameon=False, fontsize=20, handlelength=1.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [f"{n:,}" for n in lengths])
    ax.minorticks_off()
    ax.set_xlim(lengths[0] / 1.2, lengths[-1] * 1.2)
    ax.set_ylim(0, 180)
    ax.set_xlabel("Idle prefix length (tokens)", fontsize=22)
    ax.set_ylabel("Return TTFT (ms)", fontsize=22)
    fig.tight_layout()
    save(fig, "fig_costs")
    return data


def median(values):
    values = sorted(values)
    k = len(values) // 2
    return values[k] if len(values) % 2 else (values[k - 1] + values[k]) / 2


def policies():
    points = []
    for when, run, kind in RUNS:
        rows = list(csv.DictReader((EXP / run / "metrics.csv").open()))
        for scenario in dict.fromkeys(r["scenario"] for r in rows):
            arm = {r["policy"]: float(r["return_ttft_mean_ms"]) for r in rows if r["scenario"] == scenario}
            for policy, mean in arm.items():
                if policy == "lru" or not any(policy in members for _, members, _ in ROWS):
                    continue
                points.append(dict(run=run, scenario=scenario, date=when, kind=kind, policy=policy,
                                   lru_ms=arm["lru"], policy_ms=mean, delta_percent=100 * (mean / arm["lru"] - 1)))
    fig, ax = figure(W, 600)
    xmin, xmax = -14, 27
    ax.axvspan(-5, 5, color="#E2EFEE", zorder=0, lw=0)
    ax.axvline(0, color=BODY, lw=1.6, ls="--", zorder=1)
    summary = {}
    for y, (label, members, colour) in enumerate(reversed(ROWS)):
        row = [p for p in points if p["policy"] in members]
        for i, p in enumerate(sorted(row, key=lambda p: p["delta_percent"])):
            held = p["kind"] == "held-out"
            ax.scatter(p["delta_percent"], y - 0.12 + ((i % 3) - 1) * 0.13, s=110, marker="o" if held else "s", zorder=3,
                       facecolor=colour if held else PAPER, edgecolor=colour, linewidth=2)
        mid = median([p["delta_percent"] for p in row])
        summary[label] = dict(n=len(row), median_percent=mid,
                              held_out_median_percent=median([p["delta_percent"] for p in row if p["kind"] == "held-out"]),
                              synthetic_median_percent=median([p["delta_percent"] for p in row if p["kind"] == "synthetic"] or [0]))
        # Row label on one line above its points: name left, count and median right.
        chip = dict(boxstyle="square,pad=0.08", facecolor=PAPER, edgecolor="none")
        ax.text(xmin + 0.4, y + 0.2, label, ha="left", va="bottom", color=colour, fontsize=22, fontweight="bold",
                bbox=chip, zorder=4)
        ax.text(xmax - 0.4, y + 0.2, f"n = {len(row)} · median {mid:+.1f}%", ha="right", va="bottom",
                color=colour, fontsize=20, bbox=chip, zorder=4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.55, len(ROWS) - 0.35)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("TTFT vs. LRU (%), negative = faster", fontsize=22)
    ax.scatter([], [], s=110, marker="o", facecolor=BODY, edgecolor=BODY, label="held-out")
    ax.scatter([], [], s=110, marker="s", facecolor=PAPER, edgecolor=BODY, linewidth=2, label="synthetic")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=20, handletextpad=0.2,
              columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig_policies")
    return dict(points=points, summary=summary)


def information():
    core = json.loads((EXP / "live_policy_oracle/core_figure/core_figure_data.json").read_text())["points"]
    labels = {"statevalue_oracle_no_end": "ε = 0", "statevalue_oracle_eps10": "ε = 0.1",
              "statevalue_oracle_eps20": "ε = 0.2", "statevalue_oracle_eps30": "ε = 0.3"}
    oracle = sorted(labels, key=lambda p: core[p]["auc"])
    fig, ax = figure(W, 420)
    ax.axhline(0, color=BODY, lw=1.6, ls="--")
    ax.plot([core[p]["auc"] for p in oracle], [core[p]["restores_avoided"] for p in oracle],
            color=TEAL, lw=3, marker="o", ms=12, zorder=3)
    offsets = {"statevalue_oracle_no_end": (0, 14, "center"), "statevalue_oracle_eps10": (0, -30, "center"),
               "statevalue_oracle_eps20": (-12, 6, "right"), "statevalue_oracle_eps30": (0, -30, "center")}
    for p in oracle:
        dx, dy, ha = offsets[p]
        ax.annotate(labels[p], (core[p]["auc"], core[p]["restores_avoided"]), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=20, color=TEAL)
    fitted = core["statevalue"]
    ax.plot(fitted["auc"], fitted["restores_avoided"], "D", ms=13, color=ORANGE, zorder=3)
    ax.annotate("fitted p", (fitted["auc"], fitted["restores_avoided"]), textcoords="offset points",
                xytext=(14, -4), fontsize=20, color=ORANGE, fontweight="bold", va="center")
    ax.text(1.02, 0.6, "LRU", color=BODY, fontsize=20, ha="right", va="bottom")
    ax.set_xlim(0.6, 1.03)
    ax.set_ylim(-5, 18)
    ax.set_xlabel("Return-prediction quality (AUC)", fontsize=22)
    ax.set_ylabel("Misses avoided", fontsize=22)
    fig.tight_layout()
    save(fig, "fig_information")
    return {p: dict(auc=core[p]["auc"], restores_avoided=core[p]["restores_avoided"], saved_ms=core[p]["saved_ms"])
            for p in core}


# Same frozen Sep 5 cohorts, return model and cost profile; only the CPU tier differs. Two runs each,
# pooled over matched returns (decisions are identical across runs; timing is not).
TIER_RUNS = {"on": [EXP / "live_policy_oracle/noise_sep05/requests.csv", EXP / "live_policy_oracle/noise_sep05_rep2/requests.csv"],
             "off": [EXP / "live_policy_recompute/sep05/requests.csv", EXP / "live_policy_recompute/sep05_rep2/requests.csv"]}
TIER_LABELS = {"on": ["Sep 5, CPU tier", "Sep 5 rep2, CPU tier"], "off": ["Sep 5, recompute", "Sep 5 rep2, recompute"]}
TIER_ROWS = [("statevalue_oracle_no_end", "Known returns"), ("statevalue_oracle_eps20", "20% labels flipped"),
             ("statevalue_oracle_eps30", "30% labels flipped"), ("statevalue", "Fitted StateValue")]


def paired_saving(paths, policy):
    """Mean return-TTFT saving vs. LRU over matched returns pooled across runs, with a 95% request-level bootstrap."""
    arms = {}
    for run, path in enumerate(paths):
        for r in csv.DictReader(path.open()):
            if r["stage"] == "measurement" and r["role"] == "return":
                arms.setdefault(r["policy"], {})[(run, r["seed"], r["pair_round"], r["sequence"])] = float(r["ttft_ms"])
    ref, alt = arms["lru"], arms[policy]
    diffs = [ref[k] - alt[k] for k in ref]
    rng = random.Random(0)
    boot = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
    return dict(saved_ms=statistics.mean(diffs), low_ms=boot[125], high_ms=boot[-126], n=len(diffs),
                lru_ms=statistics.mean(ref.values()))


def tier():
    decomposition = json.loads((EXP / "live_policy_recompute/path_decomposition/path_decomposition.json").read_text())
    by_run = {r["run"]: r["miss_penalty_ms"] for r in decomposition["lru"]}
    penalty = {tier: [by_run[label] for label in labels] for tier, labels in TIER_LABELS.items()}
    data = {tier: {p: paired_saving(paths, p) for p, _ in TIER_ROWS} for tier, paths in TIER_RUNS.items()}
    per_run = {tier: {p: [paired_saving([path], p) for path in paths] for p, _ in TIER_ROWS} for tier, paths in TIER_RUNS.items()}
    fig, ax = figure(W, 480)
    ax.axvline(0, color=BODY, lw=1.6, ls="--", zorder=1)
    span = {tier: f"{min(v):.0f}–{max(v):.0f}" for tier, v in penalty.items()}
    looks = {"on": (TEAL, "o", 0.17, f"CPU tier on (miss +{span['on']} ms)"),
             "off": (ORANGE, "s", -0.17, f"CPU tier off (miss +{span['off']} ms)")}
    for tier_name, (colour, marker, dy, label) in looks.items():
        for i, (p, _) in enumerate(TIER_ROWS):
            d = data[tier_name][p]
            y = len(TIER_ROWS) - 1 - i + dy
            ax.plot([d["low_ms"], d["high_ms"]], [y, y], color=colour, lw=3, solid_capstyle="round", zorder=2)
            ax.plot(d["saved_ms"], y, marker, ms=12, color=colour, mec=PAPER, mew=1.5, zorder=3,
                    label=label if i == 0 else None)
    top = len(TIER_ROWS) - 1
    for tier_name, dy in (("on", 0.17), ("off", -0.17)):
        d = data[tier_name]["statevalue_oracle_no_end"]
        ax.annotate(f"{d['saved_ms']:+.1f} ms", (d["high_ms"], top + dy), textcoords="offset points",
                    xytext=(10, 0), va="center", fontsize=20, color=INK, fontweight="bold")
    ax.text(0.2, top + 0.52, "LRU", color=BODY, fontsize=20, va="bottom")
    ax.set_yticks(range(len(TIER_ROWS)), [label for _, label in reversed(TIER_ROWS)], fontsize=20, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-7.5, 21)
    ax.set_ylim(-0.55, top + 0.75)
    ax.set_xlabel("TTFT saved vs. LRU (ms)", fontsize=22)
    fig.legend(loc="upper center", ncol=1, frameon=False, fontsize=20, handlelength=0.8,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    save(fig, "fig_tier")
    return dict(miss_penalty_ms=penalty, savings=data, per_run=per_run)


def main():
    style()
    data = dict(gaps=gaps(), costs=costs(), policies=policies(), information=information(), tier=tier())
    (OUT / "figures_data.json").write_text(json.dumps(data, indent=2) + "\n")
    c = data["costs"]
    print("keep vs offload", [round(v, 1) for v in c["keep_vs_offload_ms"]],
          "offload vs recompute", [round(v, 1) for v in c["offload_vs_recompute_ms"]],
          "keep vs recompute", [round(v, 1) for v in c["keep_vs_recompute_ms"]])
    for label, s in data["policies"]["summary"].items():
        print(label, {k: round(v, 2) for k, v in s.items()})
    for tier_name, rows in data["tier"]["savings"].items():
        print("CPU tier", tier_name, {p: [round(d[k], 2) for k in ("saved_ms", "low_ms", "high_ms")] + [round(100 * d["saved_ms"] / d["lru_ms"], 1)]
                                      for p, d in rows.items()})
        print("   per run", {p: [round(d["saved_ms"], 2) for d in runs] for p, runs in data["tier"]["per_run"][tier_name].items()})
    print("miss penalty", {k: [round(v, 1) for v in vs] for k, vs in data["tier"]["miss_penalty_ms"].items()})


if __name__ == "__main__":
    main()
