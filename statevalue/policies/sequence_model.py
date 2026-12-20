"""Return model fitted on calibration request sequences.

The landmark table (``statevalue.policies.statevalue``) is fitted on completed
gaps after tool calls only. This model keeps every adjacent request pair of a
calibration session and adds two signals the server observes online:

* whether the last response called a tool at all. A response without tool
  calls (``tool_type([]) == "batch:"``) hands control back to the user; the
  agent's chain is over and the next request, if any, is a human turn;
* the session's previous completed gap (its pace), in five buckets.

A session's last request counts as never returning, so estimates are
P(next request within h | waited t, features) or the discounted next return
E[exp(-remaining / tau)], not completed-gap rates. Each level of the
hierarchy pooled -> tool, or pooled -> pace -> (pace, tool), is shrunk toward
its parent with ``k`` pseudo-observations, so rare tools and long waits with
few sessions at risk fall back smoothly. Elapsed time is continuous.
"""
import bisect
from collections import defaultdict
import json
import math

from statevalue.policies.statevalue import tool_type
from statevalue.workloads.trace import number, open_trace

NO_TOOL = "batch:"
PACE_BUCKETS_S = (1.0, 3.0, 10.0, 30.0)
EPS = 1e-9


def pace_bucket(previous_gap_s):
    return None if previous_gap_s is None else bisect.bisect_right(PACE_BUCKETS_S, previous_gap_s)


def sequences(paths):
    """{session: [[tool_type, gap_s | None | "invalid"], ...]} in request order.

    ``None`` marks a session's last request (no next request); "invalid" marks a
    pair without usable timestamps."""
    out, seen = {}, set()
    for path in paths:
        with open_trace(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    session = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(session, dict) or not isinstance(session.get("requests"), list):
                    continue
                sid = f"{session.get('week')}:{session.get('session_id')}"
                if sid in seen:
                    continue
                seen.add(sid)
                requests = session["requests"]
                seq = []
                for left, right in zip(requests, requests[1:] + [None]):
                    gap = None
                    if right is not None:
                        ok = number(left.get("end_ms")) and number(right.get("start_ms"))
                        gap = max(0.0, (right["start_ms"] - left["end_ms"]) / 1000) if ok else "invalid"
                    seq.append([tool_type(left.get("tool_calls") or []), gap])
                out[sid] = seq
    return out


class Group:
    """Sorted gaps of one group; ``ends`` counts requests with no next request."""

    def __init__(self):
        self.gaps, self.ends = [], 0
        self._suffix = {}

    def at_risk(self, t):
        return len(self.gaps) - bisect.bisect_right(self.gaps, t) + self.ends

    def p(self, t, h):
        n = self.at_risk(t)
        if n == 0:
            return None, 0
        lo = bisect.bisect_right(self.gaps, t)
        return (bisect.bisect_right(self.gaps, t + h) - lo) / n, n

    def disc(self, t, tau):
        """E[exp(-(G - t) / tau) | G > t]; a request with no next one contributes 0."""
        n = self.at_risk(t)
        if n == 0:
            return None, 0
        if tau not in self._suffix:
            # S[j] = sum_{i >= j} exp(-(g_i - g_j) / tau), computed stably from the back.
            s, out = 0.0, [0.0] * len(self.gaps)
            for j in range(len(self.gaps) - 1, -1, -1):
                step = math.exp(-(self.gaps[j + 1] - self.gaps[j]) / tau) if j + 1 < len(self.gaps) else 0.0
                s = 1.0 + step * s
                out[j] = s
            self._suffix[tau] = out
        j = bisect.bisect_right(self.gaps, t)
        if j == len(self.gaps):
            return 0.0, n
        return math.exp(-(self.gaps[j] - t) / tau) * self._suffix[tau][j] / n, n


class SequenceModel:
    def __init__(self, seqs, k=30.0):
        self.k = k
        self.groups = defaultdict(Group)
        for seq in seqs.values():
            previous = None
            for tool, gap in seq:
                if gap == "invalid":
                    previous = None
                    continue
                keys = ["all"]
                if tool == NO_TOOL:
                    keys.append(("tool", NO_TOOL))
                else:
                    keys += ["tools", ("tool", tool)]
                    if previous is not None:
                        b = pace_bucket(previous)
                        keys += [("pace", b), ("pace_tool", b, tool)]
                for key in keys:
                    group = self.groups[key]
                    if gap is None:
                        group.ends += 1
                    else:
                        group.gaps.append(gap)
                # Pace follows the agent's own loop; a human turn resets it.
                previous = gap if (gap is not None and tool != NO_TOOL) else None
        for group in self.groups.values():
            group.gaps.sort()
        self.groups = dict(self.groups)
        self._cache = {}

    def summary(self):
        return {"k": self.k, "groups": len(self.groups),
                "all": dict(gaps=len(self.groups["all"].gaps), ends=self.groups["all"].ends),
                "no_tool": dict(gaps=len(self.groups[("tool", NO_TOOL)].gaps), ends=self.groups[("tool", NO_TOOL)].ends)}

    def _estimate(self, stat, t, arg, tool, previous_gap_s, use_tool, use_pace):
        b = pace_bucket(previous_gap_s) if use_pace else None
        key = (stat, round(t, 3), arg, tool if use_tool else None, b)
        if key not in self._cache:
            if use_tool and tool == NO_TOOL:
                chain = ["all", ("tool", NO_TOOL)]
            else:
                chain = ["tools"]
                if b is not None:
                    chain.append(("pace", b))
                if use_tool:
                    chain.append(("pace_tool", b, tool) if b is not None else ("tool", tool))
            estimate = None
            for level in chain:
                group = self.groups.get(level)
                if group is None:
                    continue
                own, n = getattr(group, stat)(t, arg)
                if own is None:
                    continue
                estimate = own if estimate is None else (n * own + self.k * estimate) / (n + self.k)
            self._cache[key] = 0.0 if estimate is None else estimate
        return self._cache[key]

    def p(self, t, h, tool, previous_gap_s=None, use_tool=True, use_pace=True):
        """P(next request within h | waited t, features)."""
        return self._estimate("p", t, h, tool, previous_gap_s, use_tool, use_pace)

    def disc(self, t, tau, tool, previous_gap_s=None, use_tool=True, use_pace=True):
        """E[exp(-remaining / tau) | waited t, features]; never returning counts as 0."""
        return self._estimate("disc", t, tau, tool, previous_gap_s, use_tool, use_pace)


def sequence_score(model, form, tool, elapsed_s, previous_gap_s, saving_ms, size_mib):
    """Eviction score; lower goes first. ``form`` = (kind, horizon or tau, alpha).

    The estimate multiplies the recovery saving per MiB raised to ``alpha``.
    EPS keeps every tracked prefix above untracked blocks, which score 0."""
    kind, scale, alpha = form
    estimate = (model.p if kind == "p" else model.disc)(elapsed_s, scale, tool, previous_gap_s)
    return estimate * (max(saving_ms, EPS) / size_mib) ** alpha + EPS
