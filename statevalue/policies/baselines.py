"""Retention priorities shared by replay and live eviction."""
from collections import defaultdict
from statistics import mean

from statevalue.policies.statevalue import nonnegative

BASELINE_POLICIES = ("fixed_ttl", "mean_duration")
# Live-only: the replay simulator does not implement per-tool expiry.
ADAPTIVE_TTL_POLICY = "adaptive_ttl"
LIVE_BASELINE_POLICIES = (*BASELINE_POLICIES, ADAPTIVE_TTL_POLICY)
TTL_POLICIES = ("fixed_ttl", ADAPTIVE_TTL_POLICY)


def _tool_groups(rows, purpose):
    groups = defaultdict(list)
    for row in rows:
        nonnegative(row["gap_s"], "gap_s")
        groups[row["tool_type"]].append(row)
    if not groups:
        raise ValueError(f"No eligible gaps for {purpose} calibration")
    return groups


def _eligible(group, min_gaps, min_sessions):
    return len(group) >= min_gaps and len({row["session_id"] for row in group}) >= min_sessions


def fit_mean_waits(rows, min_gaps=20, min_sessions=3):
    """Fit completed request gaps, with a pooled fallback for sparse tools."""
    groups = _tool_groups(rows, "mean-duration")
    return {
        "pooled_s": mean(row["gap_s"] for group in groups.values() for row in group),
        "by_tool_s": {
            tool: mean(row["gap_s"] for row in group)
            for tool, group in groups.items() if _eligible(group, min_gaps, min_sessions)
        },
    }


def quantile(values, q):
    """Linearly interpolated quantile, matching numpy's default method."""
    if not 0 <= q <= 1:
        raise ValueError("Quantile must lie in [0, 1]")
    xs = sorted(values)
    if not xs:
        raise ValueError("Quantile of an empty sample")
    position = q * (len(xs) - 1)
    low = int(position)
    high = min(low + 1, len(xs) - 1)
    return xs[low] + (xs[high] - xs[low]) * (position - low)


def coverage_quantile(rows, ttl_s):
    """Share of calibration gaps that return before a fixed TTL expires."""
    gaps = [nonnegative(row["gap_s"], "gap_s") for row in rows]
    if not gaps:
        raise ValueError("No eligible gaps for TTL coverage")
    return sum(gap < ttl_s for gap in gaps) / len(gaps)


def fit_adaptive_ttls(rows, q, min_gaps=20, min_sessions=3):
    """Per-tool TTL at quantile q of completed gaps, pooled for sparse tools.

    Uses the same eligibility rule as the mean-duration fit."""
    groups = _tool_groups(rows, "adaptive TTL")
    return {
        "quantile": q,
        "pooled_s": quantile([row["gap_s"] for group in groups.values() for row in group], q),
        "by_tool_s": {
            tool: quantile([row["gap_s"] for row in group], q)
            for tool, group in groups.items() if _eligible(group, min_gaps, min_sessions)
        },
    }


def adaptive_ttl_s(ttls, tool):
    return ttls["by_tool_s"].get(tool, ttls["pooled_s"])


def ttl_expired(elapsed_s, ttl_s):
    return elapsed_s >= ttl_s


def mean_duration_priority(mean_waits, tool, saving_ms, size_mib):
    wait_s = mean_waits["by_tool_s"].get(tool, mean_waits["pooled_s"])
    # Break-even value per MiB-second of expected GPU occupancy.
    return max(0.0, saving_ms) / (size_mib * max(wait_s, 0.001))
