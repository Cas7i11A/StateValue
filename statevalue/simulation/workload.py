"""Freeze source-disjoint folds and synthetic independent-prefix event streams."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

from statevalue.policies.statevalue import tool_type, training_rows
from statevalue.workloads.trace import open_trace


def stable_int(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest(), 16)


@dataclass(frozen=True)
class Request:
    context_id: str
    session_id: str
    index: int
    start_s: float
    end_s: float
    prefix_tokens: int
    tool_type: str = "unknown"
    previous_template_gap_s: float = None


def event_stream(requests):
    """Completions precede arrivals at the same time. Durations must be positive."""
    events = []
    context_times = defaultdict(list)
    context_sizes = {}
    for request in requests:
        if (not math.isfinite(request.start_s) or not math.isfinite(request.end_s)
                or request.start_s < 0 or request.end_s <= request.start_s):
            raise ValueError("Require finite, positive request intervals")
        if type(request.prefix_tokens) is not int or request.prefix_tokens <= 0:
            raise ValueError("Invalid prefix size")
        if context_sizes.setdefault(request.context_id, request.prefix_tokens) != request.prefix_tokens:
            raise ValueError("Context prefix must remain fixed")
        context_times[request.context_id].append((request.start_s, request.end_s, request.index))
        events.extend([(request.start_s, 1, request.context_id, request.index, "access", request),
                       (request.end_s, 0, request.context_id, request.index, "idle", request)])
    for intervals in context_times.values():
        intervals.sort()
        if len({x[2] for x in intervals}) != len(intervals):
            raise ValueError("Duplicate request index")
        if any(b[0] < a[1] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("Requests overlap within a context")
    return sorted(events)


def capacity_bounds(requests, kv_bytes_per_token):
    active, peak = 0, 0
    sizes = {}
    for _, _, _, _, kind, request in event_stream(requests):
        size = request.prefix_tokens * kv_bytes_per_token
        sizes[request.context_id] = size
        active += size if kind == "access" else -size
        peak = max(peak, active)
    return dict(peak_active_bytes=peak, all_context_bytes=sum(sizes.values()))


def prepare(paths, folds=5, split_seed=2026, prefix_seed=42,
            lengths=(512, 1024, 2048, 4096), layout_seeds=(42, 43, 44), arrival_window_s=10):
    """Align sessions into a controlled overlap window; preserve within-session time."""
    if not math.isfinite(arrival_window_s) or arrival_window_s < 0:
        raise ValueError("arrival_window_s must be finite and nonnegative")
    if not lengths or any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError("Require positive integer prefix lengths")
    if not layout_seeds or len(set(layout_seeds)) != len(layout_seeds):
        raise ValueError("Layout seeds must be nonempty and unique")
    rows, extraction = training_rows(paths)
    ids = sorted({r["session_id"] for r in rows}, key=lambda sid: stable_int(split_seed, sid))
    if not 2 <= folds <= len(ids):
        raise ValueError("Need at least two folds and one contributing session per fold")
    assignment = {sid: i % folds for i, sid in enumerate(ids)}
    indexed = {(r["session_id"], r["gap_index"]): r for r in rows}
    raw, seen = {}, set()
    for path in paths:
        with open_trace(path) as stream:
            for line in stream:
                try:
                    session = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(session, dict):
                    continue
                sid = f"{session.get('week')}:{session.get('session_id')}"
                if sid in assignment and sid not in seen:
                    raw[sid] = session
                    seen.add(sid)
    segments = []
    excluded_zero_duration = 0
    for sid in ids:
        indices = sorted(r["gap_index"] for r in rows if r["session_id"] == sid)
        runs = []
        for index in indices:
            if not runs or index != runs[-1][-1] + 1:
                runs.append([])
            runs[-1].append(index)
        for indices in runs:
            requests = raw[sid]["requests"][indices[0]:indices[-1] + 2]
            if any(r["end_ms"] <= r["start_ms"] for r in requests):
                excluded_zero_duration += 1
                continue
            context = f"{sid}:segment-{indices[0]}"
            tokens = lengths[stable_int(prefix_seed, context) % len(lengths)]
            segments.append((sid, context, indices[0], requests, tokens))
    layouts = {}
    for seed in layout_seeds:
        requests = []
        for sid, context, first, segment, tokens in segments:
            origin = raw[sid]["requests"][0]["start_ms"]
            arrival = (stable_int(seed, sid) % 10**9) / 10**9 * arrival_window_s
            for offset, raw_request in enumerate(segment):
                feature = indexed.get((sid, first + offset))
                requests.append(Request(
                    context, sid, first + offset,
                    (raw_request["start_ms"] - origin) / 1000 + arrival,
                    (raw_request["end_ms"] - origin) / 1000 + arrival, tokens,
                    feature["tool_type"] if feature else tool_type(raw_request.get("tool_calls", [])),
                    feature["previous_template_gap_s"] if feature else None))
        event_stream(requests)
        layouts[str(seed)] = [asdict(r) for r in requests]
    if not segments:
        raise ValueError("No positive-duration eligible segments")
    return dict(schema_version=1, folds=folds, assignment=assignment,
                split_seed=split_seed, prefix_seed=prefix_seed, prefix_lengths=list(lengths),
                arrival_window_s=arrival_window_s, layouts=layouts, training_rows=rows,
                audit=dict(**extraction, contexts=len(segments),
                           requests_per_layout=len(next(iter(layouts.values()))),
                           excluded_nonpositive_duration_segments=excluded_zero_duration),
                semantics="Independent fixed prefixes per eligible segment; sessions aligned into a synthetic arrival window; observed within-session times unchanged")
