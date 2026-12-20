"""Offline return lookup and pressure-triggered StateValue decisions.

No inference server is contacted by this module. Command history is a completed
single-call *request gap* proxy, not an independently measured tool runtime.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics

from statevalue.workloads.trace import file_sha256, open_trace
from statevalue.profiling.wait_gaps import extract

AGES = [0, .5, 1, 2, 5, 10, 30, 60, 120]


def nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def history_bucket(previous_gap_s):
    if previous_gap_s is None:
        return "missing"
    nonnegative(previous_gap_s, "previous_gap_s")
    return ("le1" if previous_gap_s <= 1 else "le10" if previous_gap_s <= 10
            else "le60" if previous_gap_s <= 60 else "gt60")


def tool_type(tools):
    categories = sorted(str(t.get("category") or t.get("name") or "unknown") for t in tools)
    return categories[0] if len(categories) == 1 else "batch:" + "+".join(categories)


def command_template_key(tool):
    # Preserve the trace's anonymization. Do not equate templates to exact commands.
    arguments = tool.get("arguments")
    if not arguments:
        return None
    payload = [tool.get("name"), arguments]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def training_rows(paths):
    rows, _, audit, exclusions = extract(paths)
    indexed = {(r["session_id"], r["gap_index"]): r for r in rows}
    seen = set()
    for path in paths:
        with open_trace(path) as stream:
            for line in stream:
                try:
                    session = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(session, dict):
                    continue
                if not isinstance(session.get("requests"), list):
                    continue
                sid = f"{session.get('week')}:{session.get('session_id')}"
                if sid in seen:
                    continue
                seen.add(sid)
                history = {}
                for index, left in enumerate(session.get("requests", [])[:-1]):
                    row = indexed.get((sid, index))
                    if row is None:
                        continue
                    tools = left["tool_calls"]
                    key = command_template_key(tools[0]) if len(tools) == 1 else None
                    # A previous eligible gap ends at an earlier request's start.
                    # Read history BEFORE recording the current gap's outcome.
                    completed = history.get(key) if key else None
                    previous = (completed[1] if completed and completed[0] <= left["end_ms"] else None)
                    row.update(tool_type=tool_type(tools), previous_template_gap_s=previous,
                               history_bucket=history_bucket(previous))
                    if key:
                        completed_at = session["requests"][index + 1]["start_ms"]
                        if completed is None or completed_at >= completed[0]:
                            history[key] = (completed_at, row["gap_s"])
    return rows, dict(audit=audit, exclusions=exclusions)


def cell_key(level, tool, bucket, age):
    return json.dumps([level, tool, bucket, age], separators=(",", ":"))


def fit(rows, horizon_s=10, ages=AGES, min_gaps=20, min_sessions=3):
    if not rows:
        raise ValueError("No eligible completed gaps")
    if nonnegative(horizon_s, "horizon_s") == 0:
        raise ValueError("horizon_s must be positive")
    ages = sorted(set(ages))
    if not ages or ages[0] != 0 or any(nonnegative(t, "age") != t for t in ages):
        raise ValueError("Age grid must start at zero")
    if min_gaps < 1 or min_sessions < 1:
        raise ValueError("Support thresholds must be positive")
    groups = defaultdict(list)
    for row in rows:
        nonnegative(row["gap_s"], "gap_s")
        tool, bucket = row["tool_type"], row["history_bucket"]
        for level, t, b in (("tool_history", tool, bucket), ("tool", tool, "*"), ("pooled", "*", "*")):
            groups[(level, t, b)].append(row)
    cells = {}
    for (level, tool, bucket), group in sorted(groups.items()):
        for age in ages:
            risk = [r for r in group if r["gap_s"] > age]
            successes = sum(r["gap_s"] <= age + horizon_s for r in risk)
            sessions = len({r["session_id"] for r in risk})
            cells[cell_key(level, tool, bucket, age)] = dict(
                probability=(successes + 1) / (len(risk) + 2), risk_gaps=len(risk),
                risk_sessions=sessions, successes=successes,
                supported=len(risk) >= min_gaps and sessions >= min_sessions)
    return dict(schema_version=1, target="next_same_chain_llm_request_gap",
                horizon_s=horizon_s, ages_s=ages, min_gaps=min_gaps, min_sessions=min_sessions,
                constant_probability=(sum(r["gap_s"] <= horizon_s for r in rows) + 1) / (len(rows) + 2),
                cells=cells, training_gaps=len(rows), training_sessions=len({r["session_id"] for r in rows}),
                limitations=["completed observed returns only; not a non-return model",
                             "elapsed time rounded down to a precomputed landmark",
                             "anonymized command-template history is a single-call request-gap proxy",
                             "same-chain next request is a reuse opportunity; actual prefix compatibility must be checked by the serving adapter",
                             "batch target is one next-request gap, not min/max of reported tool latencies"])


def predict(model, tool, elapsed_s, previous_gap_s=None, *, use_history=True, tail="constant"):
    """tail="constant" (the original rule) returns the pooled base rate beyond the
    last landmark or when no level is supported. tail="last" instead uses the
    latest supported landmark at or below the elapsed time, so a long wait never
    looks likelier to return than a shorter one."""
    nonnegative(elapsed_s, "elapsed_s")
    if tail not in ("constant", "last"):
        raise ValueError("tail must be 'constant' or 'last'")
    bucket = history_bucket(previous_gap_s)
    ages = model["ages_s"]
    index = bisect_right(ages, elapsed_s) - 1
    levels = [("tool_history", tool, bucket)] if use_history and previous_gap_s is not None else []
    levels += [("tool", tool, "*"), ("pooled", "*", "*")]
    # Beyond the last landmark there is no age-conditioned support. Never turn
    # an empty risk set into zero probability or silently extrapolate the tail.
    candidates = ([ages[index]] if elapsed_s <= ages[-1] else []) if tail == "constant" else ages[index::-1]
    for age in candidates:
        for level, t, b in levels:
            cell = model["cells"].get(cell_key(level, t, b, age))
            if cell and cell["supported"]:
                return dict(**cell, source=level, landmark_s=age, history_bucket=bucket)
    return dict(probability=model["constant_probability"], source="constant_fallback",
                landmark_s=None, history_bucket=bucket, supported=False,
                risk_gaps=0, risk_sessions=0)


class RecoveryCosts:
    """Interpolate only inside measured prefix lengths; no silent extrapolation."""
    def __init__(self, report):
        if report.get("passed") is not True:
            raise ValueError("Recovery profile must have passed acceptance")
        self.model = report["model"]
        self.paths = defaultdict(dict)
        for row in report["statistics"]:
            cost = nonnegative(row["ttft"]["median_ms"], "median_ms")
            self.paths[row["action"]][row["prefix_tokens"]] = cost
        self.lengths = sorted(self.paths["retain"])
        if not self.lengths or any(sorted(self.paths[a]) != self.lengths for a in ("offload", "discard")):
            raise ValueError("Need all three recovery paths at every measured length")

    def at(self, tokens):
        nonnegative(tokens, "prefix_tokens")
        if not self.lengths[0] <= tokens <= self.lengths[-1]:
            raise ValueError("Prefix outside recovery profile; profile this length first")
        hi = bisect_right(self.lengths, tokens)
        lo = self.lengths[hi - 1]
        upper = self.lengths[hi] if hi < len(self.lengths) else lo
        weight = (tokens - lo) / (upper - lo) if upper != lo else 0
        return {a: v[lo] + weight * (v[upper] - v[lo]) for a, v in self.paths.items()}


@dataclass(frozen=True)
class IdleState:
    state_id: str
    prefix_tokens: int
    gpu_bytes: int
    tool_type: str
    elapsed_s: float
    previous_template_gap_s: float = None
    cpu_copy: bool = False
    evictable: bool = True

    def __post_init__(self):
        if not isinstance(self.state_id, str) or not self.state_id:
            raise ValueError("state_id must be a nonempty string")
        if not isinstance(self.tool_type, str) or not self.tool_type:
            raise ValueError("tool_type must be a nonempty string")
        for key in ("prefix_tokens", "gpu_bytes"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.cpu_copy) is not bool or type(self.evictable) is not bool:
            raise ValueError("cpu_copy and evictable must be booleans")
        nonnegative(self.elapsed_s, "elapsed_s")
        if self.previous_template_gap_s is not None:
            nonnegative(self.previous_template_gap_s, "previous_template_gap_s")


def decide(model, costs, states, bytes_to_free, offload_control_ms=0, discard_control_ms=0):
    """Greedy marginal-loss density; exclusive reclaimable bytes, not shared KV.

    cpu_copy means a complete, confirmed, still resident CPU copy. Its storage
    cost is sunk. New CPU writes and CPU-budget allocation are not modeled here.
    """
    nonnegative(bytes_to_free, "bytes_to_free")
    nonnegative(offload_control_ms, "offload_control_ms")
    nonnegative(discard_control_ms, "discard_control_ms")
    if len({s.state_id for s in states}) != len(states):
        raise ValueError("Duplicate state IDs")
    ranked = []
    for state in states:
        if nonnegative(state.gpu_bytes, "gpu_bytes") == 0:
            raise ValueError("gpu_bytes must count positive exclusive reclaimable bytes")
        if not state.evictable:
            ranked.append(dict(state_id=state.state_id, action="retain", protected=True,
                               gpu_bytes=state.gpu_bytes))
            continue
        forecast = predict(model, state.tool_type, state.elapsed_s, state.previous_template_gap_s)
        p = forecast["probability"]
        latencies = costs.at(state.prefix_tokens)
        options = {"discard": p * latencies["discard"] + discard_control_ms}
        if state.cpu_copy:
            options["offload"] = p * latencies["offload"] + offload_control_ms
        fallback = min(options, key=lambda a: (options[a], a))
        marginal = options[fallback] - p * latencies["retain"]
        ranked.append(dict(state_id=state.state_id, action="retain", protected=False,
                           gpu_bytes=state.gpu_bytes, forecast=forecast,
                           fallback_action=fallback, recovery_ms=latencies,
                           expected_release_penalty_ms=marginal,
                           score_ms_per_mib=marginal / (state.gpu_bytes / 2**20)))
    available = sum(r["gpu_bytes"] for r in ranked if not r["protected"])
    # Do not return an executable partial plan if protected states prevent relief.
    if available < bytes_to_free:
        raise ValueError("Insufficient evictable bytes; active/shared/protected state cannot be released")
    freed = 0
    for row in sorted((r for r in ranked if not r["protected"]),
                      key=lambda r: (r["score_ms_per_mib"], r["state_id"])):
        if freed >= bytes_to_free:
            break
        row["action"] = row["fallback_action"]
        freed += row["gpu_bytes"]
    return dict(schema_version=1, kind="statevalue_decision_plan", requested_bytes=bytes_to_free,
                planned_reclaimable_bytes=freed, horizon_s=model["horizon_s"], decisions=ranked,
                scope="planner_only_exclusive_idle_states",
                cost_note="Zero control overhead is an optimistic default; profile it before performance claims")


def execute_isolated(plan, states, controller):
    """Bridge ONLY to the existing owned, global single-prefix executor."""
    if len(states) != 1 or len(plan["decisions"]) != 1:
        raise ValueError("Global executor cannot apply a multi-state plan")
    state, row = states[0], plan["decisions"][0]
    if row["state_id"] != state.state_id or not state.evictable or not state.cpu_copy:
        raise ValueError("Existing executor requires one idle isolated prefix with confirmed CPU storage")
    return controller.apply(row["action"], state.prefix_tokens)


def heldout_diagnostic(rows, **fit_options):
    """Session-held-out diagnostic, with same-session PAST history at test time."""
    scores = defaultdict(list)
    coverage = defaultdict(int)
    for sid in sorted({r["session_id"] for r in rows}):
        train = [r for r in rows if r["session_id"] != sid]
        if not train:
            continue
        model = fit(train, **fit_options)
        local = defaultdict(list)
        for row in rows:
            if row["session_id"] != sid:
                continue
            for age in (0, 1, 5, 10, 30):
                if row["gap_s"] <= age:
                    continue
                label = int(row["gap_s"] <= age + model["horizon_s"])
                history = predict(model, row["tool_type"], age, row["previous_template_gap_s"])
                coverage[history["source"]] += 1
                forecasts = {"constant": model["constant_probability"],
                             "pooled_elapsed": predict(model, "__unseen_pooled__", age, use_history=False)["probability"],
                             "tool_elapsed": predict(model, row["tool_type"], age, use_history=False)["probability"],
                             "tool_elapsed_history": history["probability"]}
                for name, p in forecasts.items():
                    local[name].append((p - label)**2)
        for name, values in local.items():
            scores[name].append(statistics.mean(values))
    return dict(method="leave-one-source-session-out; equal session weight; completed returns only",
                landmark_ages_s=[0, 1, 5, 10, 30],
                macro_brier={name: statistics.mean(values) for name, values in scores.items()},
                tested_sessions=len(next(iter(scores.values()), [])),
                history_prediction_sources=dict(coverage),
                note="Retrospective diagnostic, not evidence of cache-policy performance")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("inputs", type=Path, nargs="+")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--horizon", type=float, default=10)
    train.add_argument("--min-gaps", type=int, default=20)
    train.add_argument("--min-sessions", type=int, default=3)
    train.add_argument("--evaluate", action="store_true")
    plan = sub.add_parser("plan")
    plan.add_argument("--model", type=Path, required=True)
    plan.add_argument("--costs", type=Path, required=True)
    plan.add_argument("--states", type=Path, required=True, help="JSON list of IdleState objects")
    plan.add_argument("--bytes-to-free", type=int, required=True)
    plan.add_argument("--offload-control-ms", type=float, default=0)
    plan.add_argument("--discard-control-ms", type=float, default=0)
    plan.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        rows, audit = training_rows(args.inputs)
        options = dict(horizon_s=args.horizon, min_gaps=args.min_gaps, min_sessions=args.min_sessions)
        result = fit(rows, **options)
        result.update(audit=audit, sources={str(p): file_sha256(p) for p in args.inputs},
                      implementation_sha256=file_sha256(Path(__file__)),
                      history_rows=sum(r["previous_template_gap_s"] is not None for r in rows))
        if args.evaluate:
            result["heldout"] = heldout_diagnostic(rows, **options)
        write_json(args.output, result)
        print(json.dumps({k: result[k] for k in ("training_gaps", "training_sessions", "history_rows")}))
        if "heldout" in result:
            print(json.dumps(result["heldout"]))
    else:
        model = json.loads(args.model.read_text())
        costs = RecoveryCosts(json.loads(args.costs.read_text()))
        states = [IdleState(**r) for r in json.loads(args.states.read_text())]
        result = decide(model, costs, states, args.bytes_to_free, args.offload_control_ms, args.discard_control_ms)
        result["source_sha256"] = {str(p): file_sha256(p) for p in (args.model, args.costs, args.states)}
        write_json(args.output, result)
        print(json.dumps({"actions": {r["state_id"]: r["action"] for r in result["decisions"]},
                          "planned_reclaimable_bytes": result["planned_reclaimable_bytes"]}))


if __name__ == "__main__":
    main()
