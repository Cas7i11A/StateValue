"""Screen eviction policies offline with the exact block replay.

Placement in the live replay depends only on the allocator rules and the
scores, and ``validate_sim`` reproduces every live allocation, so misses
here are the misses a live run would see. Latency is estimated per return
from the measured recovery profile: retain(L) plus the fallback premium for
the missing share of the prefix (CPU load with the tier, recompute without).

Splits (cohorts from ``make_cohorts``):
  dev        Sep 1-3, and Sep 4 seeds 45 and up
  test_std   Sep 4 and Sep 5 seeds 42-44 (the cohorts of the live replays)
  test_fresh Sep 5 seeds 45 and up (never used by any run)

With --chains the cohorts replay whole tool chains (cohorts-chain-DAY.json).

Usage: python -m experiments.policy_iteration.screen OUT.json SPLIT [--chains] [--only NAME,...]
       [--set candidates|ablations|baselines] [--gpu-mib N] [--costs PROFILE.json] [--seq SEQUENCES.json]
       [--day DAY]
--costs swaps the recovery profile (and bytes per token) used by the scores and the
latency estimate; --seq refits the sequence model on another calibration dump;
--day restricts the split to one day's cohorts (to run days in parallel).
STATEVALUE_SIM_DIR overrides the directory holding the cohorts and sequence dumps (default runs/sim).
"""
import argparse
import json
import os
from pathlib import Path

from experiments.policy_iteration.policies import SequenceModel, history_hook, scorer
from statevalue.policies.statevalue import RecoveryCosts
from statevalue.simulation.block_policies import live_scorer
from statevalue.simulation.blocks import replay

ROOT = Path(__file__).resolve().parents[2]
SIM = Path(os.environ.get("STATEVALUE_SIM_DIR", ROOT / "runs/sim"))  # cohorts and sequence dumps
TABLE = ROOT / "runs/live-policy/four-logical-02/fitted-return-model.json"
COSTS = ROOT / "experiments/recovery_cost_profile/results.json"
SEQUENCES = SIM / "seq-2026-08-30.json"
DAYS = ["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04", "2026-09-05"]


def split_of(day, seed):
    if day in DAYS[:3] or (day == DAYS[3] and seed >= 45):
        return "dev"
    return "test_std" if seed <= 44 else "test_fresh"


def cohorts(split, chains=False):
    for day in DAYS:
        path = SIM / f"cohorts{'-chain' if chains else ''}-{day}.json"
        if not path.exists():
            continue
        for w in json.loads(path.read_text()):
            if split_of(day, w["seed"]) == split:
                yield day, w


def candidates(costs, table, seq):
    out = {"lru": None,
           "statevalue": live_scorer("statevalue", table, costs),
           "oracle_p10": live_scorer("statevalue_oracle", table, costs),
           "belady": scorer("belady", costs),
           "belady_bytes": scorer("belady_bytes", costs),
           "recency": scorer("recency", costs),
           "recency_notool": scorer("recency_notool", costs)}
    for h in (2, 5, 10):
        for alpha in (0, 1):
            out[f"model_both_h{h}_a{alpha}"] = scorer("model", costs, seq, h=h, alpha=alpha)
    for tau in (1, 2, 5, 10, 30):
        for alpha in (0, 1):
            out[f"disc_tau{tau}_a{alpha}"] = scorer("disc", costs, seq, tau=tau, alpha=alpha)
        out[f"disc_end_oracle_tau{tau}_a1"] = scorer("disc_end_oracle", costs, seq, tau=tau, alpha=1)
        out[f"disc_time_oracle_tau{tau}_a1"] = scorer("disc_time_oracle", costs, seq, tau=tau, alpha=1)
    # The live controller's code path; must equal the disc entry of its form exactly.
    out["live_statevalue_seq"] = live_scorer("statevalue_seq", table, costs, sequence_model=seq)
    return out


def baselines(costs, table, seq):
    """Model-free and classic cache policies against the chosen sequence-model policy."""
    return {"lru": None, "statevalue": live_scorer("statevalue", table, costs),
            "live_statevalue_seq": live_scorer("statevalue_seq", table, costs, sequence_model=seq),
            "recency_notool": scorer("recency_notool", costs),
            "lru2": scorer("lru2", costs), "lfu": scorer("lfu", costs),
            "pace_rule": scorer("pace_rule", costs),
            "pace_rule_value": scorer("pace_rule_value", costs, tau=2.0, alpha=1.0)}


def ablations(costs, table, seq):
    """The chosen form (disc, tau 2 s, value per MiB) with one signal removed at a time."""
    out = {"lru": None, "statevalue": live_scorer("statevalue", table, costs),
           "live_statevalue_seq": live_scorer("statevalue_seq", table, costs, sequence_model=seq)}
    for label, flags in (("no_reply_signal", dict(reply=False)), ("no_tool_types", dict(tooltype=False)),
                         ("no_pace", dict(pace=False)), ("reply_only", dict(tooltype=False, pace=False)),
                         ("pace_only", dict(reply=False, tooltype=False)),
                         ("elapsed_only", dict(reply=False, tooltype=False, pace=False))):
        out[f"seq_{label}"] = scorer("disc_ablate", costs, seq, tau=2.0, alpha=1.0, **flags)
    out["seq_elapsed_only_a0"] = scorer("disc_ablate", costs, seq, tau=2.0, alpha=0.0,
                                        reply=False, tooltype=False, pace=False)
    return out


def estimate_ms(results, costs, tier):
    """Tier on: any miss pays the full CPU restore premium (live partial and
    zero-hit misses cost about the same). Tier off: recompute the missing share."""
    total = 0.0
    for r in results:
        if r["turn"] == 0:
            continue
        length, missing = r["prefix_tokens"], r["prefix_tokens"] - r["gpu_hit_tokens"]
        c = costs.at(length)
        if tier:
            total += c["retain"] + (c["offload"] - c["retain"]) * (missing > 0)
        else:
            total += c["retain"] + (c["discard"] - c["retain"]) * missing / length
    return total


def blocks_for(gpu_mib, costs):
    """vLLM's block count for a KV budget (256 MiB gives the live runs' 585 blocks)."""
    return int(gpu_mib * 2**20 // (16 * costs.model["kv_bytes_per_token"]))


def run(split, only=None, chains=False, which="candidates", gpu_mib=256, costs_path=COSTS, seq_path=SEQUENCES,
        day=None):
    costs = RecoveryCosts(json.loads(Path(costs_path).read_text()))
    table = json.loads(TABLE.read_text())
    seq = SequenceModel(json.loads(Path(seq_path).read_text()))
    pool = {"candidates": candidates, "ablations": ablations, "baselines": baselines}[which](costs, table, seq)
    names = [n for n in pool if only is None or n in only or n == "lru"]
    num_blocks = blocks_for(gpu_mib, costs)
    rows = []
    for cohort_day, w in cohorts(split, chains):
        if day is not None and cohort_day != day:
            continue
        hook = history_hook(w)
        for tier in (True, False):
            for name in names:
                results, _ = replay(w, pool[name], num_blocks=num_blocks, cpu_tier=tier, before_request=hook)
                returns = [r for r in results if r["turn"]]
                rows.append(dict(day=cohort_day, seed=w["seed"], tier=tier, policy=name, returns=len(returns),
                                 misses=sum(r["gpu_hit_tokens"] < r["prefix_tokens"] for r in returns),
                                 missing_tokens=sum(r["prefix_tokens"] - r["gpu_hit_tokens"] for r in returns),
                                 est_ms=estimate_ms(results, costs, tier)))
    return names, rows


def summarize(names, rows):
    lines = []
    for tier in (True, False):
        base = {(r["day"], r["seed"]): r for r in rows if r["tier"] == tier and r["policy"] == "lru"}
        returns = sum(r["returns"] for r in base.values())
        base_ms = sum(r["est_ms"] for r in base.values())
        table = []
        for name in names:
            mine = [r for r in rows if r["tier"] == tier and r["policy"] == name]
            ms = sum(r["est_ms"] for r in mine)
            wins = sum(r["est_ms"] < base[(r["day"], r["seed"])]["est_ms"] - 1e-9 for r in mine)
            losses = sum(r["est_ms"] > base[(r["day"], r["seed"])]["est_ms"] + 1e-9 for r in mine)
            table.append((ms, name, sum(r["misses"] for r in mine), sum(r["missing_tokens"] for r in mine), wins, losses))
        lines.append(f"== tier {'on' if tier else 'off'}: {len(base)} cohorts, {returns} returns, "
                     f"LRU {base_ms / returns:.2f} ms/return")
        for ms, name, misses, missing, wins, losses in sorted(table):
            lines.append(f"{name:28s} misses {misses:5d} missing-tok {missing:8d} est {ms / returns:7.2f} ms "
                         f"({(ms - base_ms) / base_ms * 100:+6.2f}%) cohorts better/worse {wins:3d}/{losses:3d}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("split", choices=["dev", "test_std", "test_fresh"])
    ap.add_argument("--only", type=lambda s: set(s.split(",")))
    ap.add_argument("--chains", action="store_true")
    ap.add_argument("--set", choices=["candidates", "ablations", "baselines"], default="candidates")
    ap.add_argument("--gpu-mib", type=int, default=256)
    ap.add_argument("--costs", type=Path, default=COSTS)
    ap.add_argument("--seq", type=Path, default=SEQUENCES)
    ap.add_argument("--day", choices=DAYS)
    args = ap.parse_args()
    names, rows = run(args.split, args.only, args.chains, args.set, args.gpu_mib, args.costs, args.seq, args.day)
    text = summarize(names, rows)
    args.out.write_text(json.dumps(dict(split=args.split, chains=args.chains, gpu_mib=args.gpu_mib, set=args.set,
                                        costs=str(args.costs), seq=str(args.seq), day=args.day, rows=rows), indent=0))
    print(text)
