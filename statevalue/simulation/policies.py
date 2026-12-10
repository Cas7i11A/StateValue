"""Victim ordering sees current candidates only, never future trace events."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    context_id: str
    last_gpu_use: float
    score_ms_per_mib: float
    action: str


def choose(policy, candidates):
    if not candidates:
        raise ValueError("No idle GPU victim; active capacity is infeasible")
    if policy == "lru":
        return min(candidates, key=lambda c: (c.last_gpu_use, c.context_id))
    if policy in ("fixed_ttl", "mean_duration"):
        return min(candidates, key=lambda c: (c.score_ms_per_mib, c.last_gpu_use, c.context_id))
    if policy in ("statevalue", "statevalue_no_history"):
        return min(candidates, key=lambda c: (c.score_ms_per_mib, c.context_id))
    raise ValueError(f"Unknown policy: {policy}")
