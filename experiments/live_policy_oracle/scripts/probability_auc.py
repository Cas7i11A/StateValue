"""Offline ranking quality (AUC) of each policy's return probability on a frozen replay.

Decision points approximate the live controller: at every replayed request time t,
each other session that is idle (has finished a request) is scored. The label is 1
when that session's next request arrives within the model horizon after t.
"""
import argparse
import bisect
import json
from pathlib import Path

from statevalue.cache.live_priority import ORACLE_NOISE, ORACLE_NO_END_POLICY
from statevalue.demos.live_interleaved import next_return_times, noise_draw
from statevalue.policies.statevalue import predict


def auc(pairs):
    pos = [p for p, y in pairs if y]
    neg = [p for p, y in pairs if not y]
    if not pos or not neg:
        return float("nan")
    neg_sorted = sorted(neg)
    total = 0.0
    for p in pos:
        lo = bisect.bisect_left(neg_sorted, p)
        hi = bisect.bisect_right(neg_sorted, p)
        total += lo + 0.5 * (hi - lo)
    return total / (len(pos) * len(neg))


def probabilities(model, workload, policy):
    horizon = model["horizon_s"]
    events = workload["events"]
    following = next_return_times(events)
    state = {}
    pairs = []
    for position, event in enumerate(events):
        now, key = event["order_time_s"], event["context"]
        for other, s in state.items():
            if other == key:
                continue
            nxt = s["next"]
            label = nxt is not None and 0.0 <= nxt - now <= horizon
            fitted = predict(model, s["tool"], now - s["idle_since"])["probability"]
            if policy == "statevalue" or nxt is None:
                p = fitted
            else:
                p = float(label)
                if s["u"] < ORACLE_NOISE.get(policy, 0.0):
                    p = 1.0 - p
            pairs.append((p, label))
        context = workload["contexts"][key]
        tool = event.get("tool_type_after", state.get(key, {}).get("tool", context["tool_type"]))
        state[key] = dict(idle_since=now, tool=tool, next=following[position],
                          u=noise_draw(workload["seed"], key, position))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workloads", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    workloads = [w for w in json.loads(args.workloads.read_text()) if w["seed"] in args.seeds]
    result = {}
    for policy in ("statevalue", ORACLE_NO_END_POLICY, *ORACLE_NOISE):
        pairs = [pair for w in workloads for pair in probabilities(model, w, policy)]
        result[policy] = dict(auc=auc(pairs), decisions=len(pairs), positives=sum(y for _, y in pairs))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
