"""Build every 16-session cohort a trace day allows, with the live runner's rules.

The first cohorts of a day reproduce the standard replays (seeds 42, 43, 44);
later seeds take sessions that no replay has used. Output: one JSON per day.

With --full-chains each session replays its whole tool chain (see
``make_trace_workloads(steps_per_session=None)``) and the output is
cohorts-chain-DAY.json; the cohorts and contexts are the same as the
three-step ones.

Usage: python -m experiments.policy_iteration.make_cohorts [--full-chains] OUT_DIR DAY [DAY ...]
"""
import json
import sys
from pathlib import Path

from statevalue.policies.statevalue import RecoveryCosts
from statevalue.workloads.live_trace import make_trace_workloads

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "freeinference_trace/release/2026-08-30_2026-09-05/traces"
DAYS = ["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04", "2026-09-05"]


def build(day, steps=3):
    source = json.loads((ROOT / "runs/plans/native-lru-probe-v2.json").read_text())
    costs = RecoveryCosts(json.loads((ROOT / "experiments/recovery_cost_profile/results.json").read_text()))
    earlier = [TRACES / f"{d}.jsonl.zst" for d in DAYS[:DAYS.index(day)]]
    args = (source, TRACES / f"{day}.jsonl.zst", TRACES / "2026-08-30.jsonl.zst")
    _, audit = make_trace_workloads(*args, [42], costs.lengths[0], costs.lengths[-1], earlier)
    count = audit["eligible_sessions"] // 16
    return make_trace_workloads(*args, list(range(42, 42 + count)), costs.lengths[0], costs.lengths[-1], earlier,
                                steps_per_session=steps)


if __name__ == "__main__":
    argv = sys.argv[1:]
    full = "--full-chains" in argv
    argv = [a for a in argv if a != "--full-chains"]
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    for day in argv[1:]:
        workloads, audit = build(day, None if full else 3)
        (out / f"cohorts{'-chain' if full else ''}-{day}.json").write_text(json.dumps(workloads))
        print(day, "cohorts", len(workloads), "audit", {k: v for k, v in audit.items() if not isinstance(v, list)}, flush=True)
