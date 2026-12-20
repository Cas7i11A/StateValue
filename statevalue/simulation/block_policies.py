"""Scorers for ``statevalue.simulation.blocks`` that reproduce ``LivePriority``.

A scorer maps (now, contexts) to {context: score}; the allocator evicts the
lowest score first. Returning None keeps vLLM's native LRU order.
"""
from statevalue.cache.live_priority import (ORACLE_NO_END_POLICY, ORACLE_NOISE, ORACLE_POLICY,
                                            SEQUENCE_POLICIES, TAIL_FIX_POLICY)
from statevalue.demos.live_interleaved import next_return_times, noise_draw
from statevalue.policies.baselines import mean_duration_priority
from statevalue.policies.sequence_model import sequence_score
from statevalue.policies.statevalue import predict

LIVE_SCORED = ("statevalue", "statevalue_no_size", "statevalue_fixed_probability", TAIL_FIX_POLICY,
               ORACLE_POLICY, ORACLE_NO_END_POLICY, *ORACLE_NOISE, "mean_duration", *SEQUENCE_POLICIES)


def recovery_terms(context, costs):
    tokens = context.prefix_blocks * 16
    recovery = costs.at(tokens)
    fallback = "offload" if context.cpu_copy else "discard"
    saving = recovery[fallback] - recovery["retain"]
    size_mib = tokens * costs.model["kv_bytes_per_token"] / 2**20
    return saving, size_mib


def live_scorer(policy, model, costs, mean_waits=None, sequence_model=None):
    """The exact score each live policy computes (see LivePriority.allocate)."""
    if policy == "lru":
        return None
    if policy not in LIVE_SCORED:
        raise ValueError(policy)

    def score(now, contexts):
        scores = {}
        for key, c in contexts.items():
            if c.idle_since is None:
                continue
            elapsed = now - c.idle_since
            saving, size = recovery_terms(c, costs)
            if policy == "mean_duration":
                scores[key] = mean_duration_priority(mean_waits, c.tool_type, saving, size)
                continue
            if policy in SEQUENCE_POLICIES:
                scores[key] = sequence_score(sequence_model, SEQUENCE_POLICIES[policy], c.tool_type, elapsed,
                                             c.extra.get("last_gap_s"), saving, size)
                continue
            next_return = c.extra.get("oracle_next_return_s")
            if policy == ORACLE_POLICY or (policy in (ORACLE_NO_END_POLICY, *ORACLE_NOISE)
                                           and next_return is not None):
                probability = float(next_return is not None
                                    and 0.0 <= next_return - now <= model["horizon_s"])
                if c.extra.get("oracle_noise_u", 1.0) < ORACLE_NOISE.get(policy, 0.0):
                    probability = 1.0 - probability
            else:
                age = 0.0 if policy == "statevalue_fixed_probability" else elapsed
                probability = predict(model, c.tool_type, age, c.extra.get("previous_gap_s"),
                                      tail="last" if policy == TAIL_FIX_POLICY else "constant")["probability"]
            scores[key] = probability * saving / (1.0 if policy == "statevalue_no_size" else size)
        return scores
    return score


def oracle_hook(workload):
    """Set the per-request fields the live runner sets before each request: the
    oracle labels, and a returning session's previous completed gap."""
    following = next_return_times(workload["events"])

    def hook(position, event, contexts):
        c = contexts[event["context"]]
        c.extra["oracle_next_return_s"] = following[position]
        c.extra["oracle_noise_u"] = noise_draw(workload["seed"], event["context"], position)
        if event["turn"] and c.idle_since is not None:
            c.extra["last_gap_s"] = event["order_time_s"] - c.idle_since
    return hook
