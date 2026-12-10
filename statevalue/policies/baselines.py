"""Retention priorities shared by replay and live eviction."""
from collections import defaultdict
from statistics import mean

from statevalue.policies.statevalue import nonnegative

BASELINE_POLICIES = ("fixed_ttl", "mean_duration")


def fit_mean_waits(rows, min_gaps=20, min_sessions=3):
    """Fit completed request gaps, with a pooled fallback for sparse tools."""
    groups = defaultdict(list)
    for row in rows:
        nonnegative(row["gap_s"], "gap_s")
        groups[row["tool_type"]].append(row)
    if not groups:
        raise ValueError("No eligible gaps for mean-duration calibration")
    return {
        "pooled_s": mean(row["gap_s"] for group in groups.values() for row in group),
        "by_tool_s": {
            tool: mean(row["gap_s"] for row in group)
            for tool, group in groups.items()
            if len(group) >= min_gaps and len({row["session_id"] for row in group}) >= min_sessions
        },
    }


def ttl_expired(elapsed_s, ttl_s):
    return elapsed_s >= ttl_s


def mean_duration_priority(mean_waits, tool, saving_ms, size_mib):
    wait_s = mean_waits["by_tool_s"].get(tool, mean_waits["pooled_s"])
    # Break-even value per MiB-second of expected GPU occupancy.
    return max(0.0, saving_ms) / (size_mib * max(wait_s, 0.001))
