"""Candidate eviction scores for offline screening with the block replay.

Every score is positive: the allocator evicts the lowest score first and
gives blocks without an owner (suffix and decode blocks) a score of 0, so
those always go before any prefix. The return model is
``statevalue.policies.sequence_model.SequenceModel``, the same code the live
controller uses.
"""
import math

from statevalue.policies.sequence_model import EPS, NO_TOOL, SequenceModel, sequence_score  # noqa: F401
from statevalue.simulation.block_policies import oracle_hook, recovery_terms


def per_byte(c, costs):
    saving, size = recovery_terms(c, costs)
    return max(saving, EPS) / size


def history_hook(workload):
    """``oracle_hook`` plus each context's request times (``access_s``), which the
    model-free baselines (LRU-2, LFU) read. Other scorers ignore the extra field."""
    base = oracle_hook(workload)

    def hook(position, event, contexts):
        base(position, event, contexts)
        contexts[event["context"]].extra.setdefault("access_s", []).append(event["order_time_s"])
    return hook


def pace_wait(c, t):
    """Model-free remaining-wait guess from the session's own pace: the previous
    completed gap minus the time already waited; once overdue, as long again as
    already waited; no previous gap yet, the time already waited (recency).
    A response without tool calls is expected never to return."""
    if c.tool_type == NO_TOOL:
        return math.inf
    gap = c.extra.get("last_gap_s")
    if gap is None or t >= gap:
        return t
    return gap - t


def scorer(name, costs, model=None, *, h=10.0, alpha=1.0, use_tool=True, use_pace=True, tau=10.0, form=None,
           reply=True, tooltype=True, pace=True):
    """Build a scorer by name. ``belady*`` read oracle fields set by ``oracle_hook``.
    ``seq`` is exactly the live controller's score for a (kind, scale, alpha) form."""

    kw_reply, kw_tooltype, kw_pace = reply, tooltype, pace

    def score(now, contexts):
        out = {}
        for key, c in contexts.items():
            if c.idle_since is None:
                continue
            t = now - c.idle_since
            if name == "seq":
                saving, size = recovery_terms(c, costs)
                out[key] = sequence_score(model, form, c.tool_type, t, c.extra.get("last_gap_s"), saving, size)
                continue
            value = per_byte(c, costs) ** alpha
            if name == "recency":                       # LRU at context granularity
                s = 1.0 / (1.0 + t)
            elif name == "recency_bytes":               # recency times cost per byte
                s = value / (1.0 + t / tau)
            elif name == "recency_notool":              # recency, but a no-tool response goes first
                s = (1e-6 if c.tool_type == NO_TOOL else 1.0) / (1.0 + t)
            elif name == "lru2":                        # LRU-K, K = 2: oldest second-last request first;
                access = c.extra.get("access_s", ())    # fewer than two requests: first, by recency
                s = 1.0 / (1.0 + now - access[-2]) if len(access) >= 2 else 1e-9 / (1.0 + t)
            elif name == "lfu":                         # fewest requests first, ties by recency
                s = len(c.extra.get("access_s", ())) + 1.0 / (1.0 + t)
            elif name == "pace_rule":                   # longest model-free remaining wait first
                r = pace_wait(c, t)
                s = 1e-9 / (1.0 + t) if r == math.inf else 1.0 / (1.0 + r)
            elif name == "pace_rule_value":             # the same wait, discounted as the model is, x value
                r = pace_wait(c, t)
                s = 0.0 if r == math.inf else math.exp(-r / tau) * value
            elif name == "model":                       # P(return within h | t, features) x value
                p = model.p(t, h, c.tool_type, c.extra.get("last_gap_s"), use_tool, use_pace)
                s = p * value
            elif name in ("disc", "disc_end_oracle", "disc_time_oracle"):
                # Discounted next return, E[exp(-R / tau)], times value. The two
                # oracle variants split Belady's advantage: one knows only which
                # sessions have ended, the other only the true return times of
                # sessions that have not.
                nxt = c.extra.get("oracle_next_return_s")
                if name == "disc_end_oracle" and nxt is None:
                    s = 0.0
                elif name == "disc_time_oracle" and nxt is not None:
                    s = math.exp(-max(nxt - now, 0.0) / tau) * value
                else:
                    s = model.disc(t, tau, c.tool_type, c.extra.get("last_gap_s"), use_tool, use_pace) * value
            elif name == "disc_ablate":
                # Drop one signal at a time without touching the library model:
                # an unseen tool name falls back to the pooled tool level.
                tool, previous = c.tool_type, c.extra.get("last_gap_s")
                if not kw_reply and tool == NO_TOOL:
                    tool = "__unseen__"
                if not kw_tooltype and tool != NO_TOOL:
                    tool = "__unseen__"
                if not kw_pace:
                    previous = None
                s = model.disc(t, tau, tool, previous) * value
            elif name == "belady":                      # true next use, nearest first
                nxt = c.extra.get("oracle_next_return_s")
                s = 0.0 if nxt is None else 1.0 / max(nxt - now, EPS)
            elif name == "belady_bytes":
                nxt = c.extra.get("oracle_next_return_s")
                s = 0.0 if nxt is None else value / max(nxt - now, EPS)
            else:
                raise ValueError(name)
            out[key] = s + EPS
        return out
    return score
