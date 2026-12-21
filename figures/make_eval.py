"""Evaluation figure (fig_eval.pdf): live paired replays, recovery paths and the GPU KV budget sweep.

    python figures/make_eval.py [extra output, e.g. fig_eval.svg or preview.png]   (needs Matplotlib)

(a) and (b) read the whole-chain live reports without a CPU tier in experiments/live_policy_chains;
the session-level bootstrap is the one in experiments/live_policy_chains/central_result.py (5,000
draws, seed 0). (c) reads the block-replay screens of the development cohorts in
experiments/policy_iteration/results.
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
REPO = OUT.parent
CHAINS = REPO / "experiments/live_policy_chains"
SIM = REPO / "experiments/policy_iteration/results"
INK, BODY, TEAL, ORANGE, GREY, PAPER = "#14213D", "#3F4A5C", "#00897B", "#B5581A", "#6B7280", "#FFFFFF"
DAYS = ("sep04", "sep05")
LIVE = {"statevalue_seq": ("StateValue", TEAL, "o", 0), "statevalue": ("Horizon\nforecast", ORANGE, "s", 1)}
# Recovery paths are ordered by cost, so they share one hue from light (cheap) to dark (costly).
PATHS = (("full", "full GPU hit", "#D9DEE7", INK), ("partial", "partial", "#8D99AE", INK),
         ("none", "recompute", "#3F4A5C", PAPER))
SWEEP = {128: ("screen-chain-dev-128mib.json", "live_statevalue_seq"),
         # This screen ran before tau was fixed at 2 s; its disc_tau2_a1 is the final policy.
         256: ("screen-chain-dev-v1.json", "disc_tau2_a1"),
         512: ("screen-chain-dev-512mib.json", "live_statevalue_seq"),
         1024: ("screen-chain-dev-1024mib.json", "live_statevalue_seq")}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": BODY, "axes.linewidth": 0.7, "xtick.color": BODY, "ytick.color": BODY,
                     "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titlesize": 8,
                     "pdf.fonttype": 42})


def live():
    """Matched returns per policy keyed by (day, cohort, round, position), their sessions and recovery paths."""
    arms, session, paths = defaultdict(dict), {}, defaultdict(Counter)
    for day in DAYS:
        with open(CHAINS / f"{day}_tier_off/requests.csv") as stream:
            for r in csv.DictReader(stream):
                if r["stage"] != "measurement" or r["role"] != "return":
                    continue
                key = (day, r["seed"], r["pair_round"], int(r["sequence"]))
                arms[r["policy"]][key] = float(r["ttft_ms"])
                session[key] = (day, r["seed"], r["context"])
                hit, prefix = int(r["gpu_hit_tokens"]), int(r["prefix_tokens"])
                paths[r["policy"]]["full" if hit >= prefix else "none" if hit == 0 else "partial"] += 1
    return arms, session, paths


def change(ref, alt, session, draws=5000):
    """Pooled change vs LRU (%) and its 95% interval when whole sessions are resampled."""
    sums = defaultdict(lambda: [0.0, 0.0])
    for key in ref:  # first-appearance order of sessions, so the draws match central_result.py
        sums[session[key]][0] += ref[key]
        sums[session[key]][1] += alt[key]
    sessions = list(sums)
    rng = random.Random(0)
    draws_pct = []
    for _ in range(draws):
        chosen = rng.choices(sessions, k=len(sessions))
        a = sum(sums[s][0] for s in chosen)
        draws_pct.append(100 * (sum(sums[s][1] for s in chosen) - a) / a)
    draws_pct.sort()
    a = sum(v[0] for v in sums.values())
    return 100 * (sum(v[1] for v in sums.values()) - a) / a, draws_pct[int(0.025 * draws)], \
        draws_pct[int(0.975 * draws) - 1]


def sweep():
    """Pooled change in estimated TTFT vs LRU (%) without the tier, development cohorts, per GPU KV budget."""
    out = {}
    for mib, (name, seq) in SWEEP.items():
        total = defaultdict(float)
        for r in json.loads((SIM / name).read_text())["rows"]:
            if not r["tier"]:
                total[r["policy"]] += r["est_ms"]
        out[mib] = {label: 100 * (total[p] / total["lru"] - 1)
                    for label, p in (("Oracle", "belady"), ("StateValue", seq), ("Horizon\nforecast", "statevalue"))}
    return out


def panel_pairs(ax, arms, session):
    pairs = defaultdict(list)
    for day in DAYS:
        with open(CHAINS / f"{day}_tier_off/paired.csv") as stream:
            for r in csv.DictReader(stream):
                pairs[r["policy"]].append(-float(r["ttft_mean_saving_percent"]))
    ax.axvline(0, color=BODY, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for policy, (label, colour, marker, y) in LIVE.items():
        mean, lo, hi = change(arms["lru"], arms[policy], session)
        values = pairs[policy]
        print(f"{label}: {mean:.2f}% [{lo:.2f}, {hi:.2f}], {sum(v < 0 for v in values)}/{len(values)} faster, "
              f"pairs {min(values):.1f} to {max(values):.1f}")
        ax.plot([lo, hi], [y - 0.3] * 2, color=INK, lw=1.0, solid_capstyle="butt", zorder=2)
        for end in (lo, hi):
            ax.plot([end] * 2, [y - 0.36, y - 0.24], color=INK, lw=1.0, zorder=2)
        ax.plot(mean, y - 0.3, "D", ms=4.2, color=INK, zorder=3)
        ax.text(hi + 0.6, y - 0.3, f"{mean:.1f}%".replace("-", "\u2212"), va="center", ha="left", fontsize=7.5)
        for i, v in enumerate(sorted(values)):
            ax.plot(v, y + 0.1 + (i % 2) * 0.12, marker, ms=4.6, color=colour, mec=PAPER, mew=0.6, zorder=4)
    ax.set_yticks([v[3] for v in LIVE.values()], [v[0] for v in LIVE.values()])
    ax.set_ylim(-0.55, 1.5)
    ax.set_xlim(-17, 6)
    ax.set_xticks([-15, -10, -5, 0, 5])
    ax.set_xlabel("Mean TTFT vs LRU (%)")
    ax.set_title("(a) Live, each paired replay", loc="left")


def panel_paths(ax, paths):
    rows = (("lru", "LRU", 2), ("statevalue", "Horizon\nforecast", 1), ("statevalue_seq", "StateValue", 0))
    for policy, label, y in rows:
        n, left = sum(paths[policy].values()), 0.0
        for kind, name, face, text in PATHS:
            share = 100 * paths[policy][kind] / n
            ax.barh(y, share, left=left, height=0.62, color=face, edgecolor=PAPER, linewidth=1.0,
                    label=name if y == 2 else None)
            ax.text(left + share / 2, y, f"{share:.0f}", ha="center", va="center", fontsize=7.5, color=text)
            left += share
        print(label, {k: f"{100 * c / n:.1f}%" for k, c in sorted(paths[policy].items())})
    # The segments are too narrow for names, so one legend row spans the panel and its row labels.
    ax.legend(loc="upper center", bbox_to_anchor=(0.25, 1.02), ncol=3, frameon=False, fontsize=7.5,
              handlelength=1.0, handleheight=0.9, handletextpad=0.4, columnspacing=0.9, borderaxespad=0)
    ax.set_yticks([r[2] for r in rows], [r[1] for r in rows])
    ax.set_ylim(-0.5, 2.85)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of returns (%)")
    ax.set_title("(b) Live, recovery path of returns", loc="left")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def panel_sweep(ax):
    data = sweep()
    xs = list(data)
    ax.axhline(0, color=BODY, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for label, colour, marker, style in (("Oracle", INK, "D", (0, (3.5, 1.5))), ("StateValue", TEAL, "o", "-"),
                                         ("Horizon\nforecast", ORANGE, "s", "-")):
        ys = [data[x][label] for x in xs]
        print(label, [f"{y:.2f}" for y in ys])
        ax.plot(xs, ys, color=colour, lw=1.4, ls=style, marker=marker, ms=4.4, mec=PAPER, mew=0.6, zorder=3)
        ax.text(xs[-1] * 1.18, ys[-1], label, va="center", ha="left", fontsize=7.5, clip_on=False)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, ["128", "256", "512", "1,024"])
    ax.minorticks_off()
    ax.set_xlim(100, 1300)
    ax.set_ylim(-24, 5)
    ax.set_yticks([-20, -15, -10, -5, 0, 5])
    ax.set_xlabel("GPU KV budget (MiB)")
    ax.set_ylabel("Est. TTFT vs LRU (%)")
    ax.set_title("(c) Replay, GPU KV budget", loc="left")


def main():
    arms, session, paths = live()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), gridspec_kw=dict(width_ratios=[1.0, 1.05, 0.82]))
    fig.patch.set_facecolor(PAPER)
    for ax in axes:
        ax.set_facecolor(PAPER)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    panel_pairs(axes[0], arms, session)
    panel_paths(axes[1], paths)
    panel_sweep(axes[2])
    fig.subplots_adjust(left=0.118, right=0.885, bottom=0.2, top=0.88, wspace=0.62)
    fig.savefig(OUT / "fig_eval.pdf", facecolor=PAPER)
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], facecolor=PAPER, dpi=200)


if __name__ == "__main__":
    main()
