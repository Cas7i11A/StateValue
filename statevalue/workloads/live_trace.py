"""Build held-out, independently cached prefixes from FreeInference tool chains."""
from collections import Counter
import json

from statevalue.baselines.workload import common_prefix, digest, synthetic_tokens
from statevalue.policies.statevalue import tool_type
from statevalue.workloads.trace import extract_segments, open_trace


def source_sessions(path):
    with open_trace(path) as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def source_id(session):
    return session["week"], session["session_id"]


def make_trace_workloads(source, trace, calibration, seeds, min_tokens, max_tokens, evaluation_exclude=(),
                         steps_per_session=3):
    """Eligibility and the replayed prefix come from a chain's first three
    steps. ``steps_per_session`` then sets how many steps are replayed: 3 (the
    original design), a larger number, or None for the whole tool chain. A chain
    is cut early only at a step that lacks block IDs or no longer shares the
    replayed prefix with the first step, so cohorts and contexts are the same
    for every setting and only later requests are added."""
    if steps_per_session is not None and steps_per_session < 3:
        raise ValueError("steps_per_session must be at least 3 or None")
    calibration_ids = {source_id(session) for session in source_sessions(calibration)}
    prior_ids = {source_id(session) for path in evaluation_exclude for session in source_sessions(path)}
    candidates, seen = [], set()
    exclusions = Counter()
    for session in source_sessions(trace):
        sid = source_id(session)
        if sid in prior_ids:
            exclusions["prior_evaluation_overlap"] += 1
            continue
        if sid in calibration_ids or sid in seen:
            exclusions["calibration_overlap" if sid in calibration_ids else "duplicate_session"] += 1
            continue
        seen.add(sid)
        try:
            segments = extract_segments(session, Counter())
        except (TypeError, ValueError):
            exclusions["invalid_session"] += 1
            continue
        requests = {r["step"]: r for r in session["requests"]}
        for segment in segments:
            steps = segment["steps"][:3]
            if len(steps) < 3:
                continue
            raw = [requests[s["source_step"]] for s in steps]
            blocks = [r.get("block_ids") for r in raw]
            if not all(isinstance(b, list) and b for b in blocks):
                continue
            shared = min(common_prefix(blocks[0], b) for b in blocks[1:])
            # Two replay tokens per source block, rounded down to a vLLM block.
            length = min(max_tokens, shared * 2 // 16 * 16)
            if length < min_tokens:
                continue
            limit = len(segment["steps"]) if steps_per_session is None else steps_per_session
            for step in segment["steps"][3:limit]:
                later = requests[step["source_step"]]
                ids = later.get("block_ids")
                if not (isinstance(ids, list) and ids) or common_prefix(blocks[0], ids) * 2 < length:
                    exclusions["chains_cut_at_prefix_break"] += 1
                    break
                steps.append(step)
                raw.append(later)
            candidates.append(dict(context=digest(sid), shared_blocks=shared, prefix_tokens=length,
                                   gaps_s=[s["gap_after_s"] for s in steps[:-1]],
                                   tools=[tool_type(r.get("tool_calls", [])) for r in raw],
                                   source_steps=[s["source_step"] for s in steps]))
            break
        else:
            exclusions["no_eligible_prefix_chain"] += 1

    # Each session contributes to exactly one workload. Selection depends on
    # hashed source identity, not on gaps, costs, or observed policy outcomes.
    candidates.sort(key=lambda c: c["context"])
    per_seed = 16
    if len(candidates) < per_seed * len(seeds):
        raise ValueError(f"Need {per_seed * len(seeds)} eligible held-out sessions, got {len(candidates)}")
    bank = sorted({token for prompt in source["prompts"].values() for token in prompt})
    workloads = []
    for i, seed in enumerate(seeds):
        contexts, events = {}, []
        cohort = candidates[i*per_seed:(i+1)*per_seed]
        for c in cohort:
            key = c["context"]
            contexts[key] = dict(tokens=synthetic_tokens(key, c["prefix_tokens"], seed, bank),
                                 tool_type="unknown", source_shared_blocks=c["shared_blocks"],
                                 source_steps=c["source_steps"], observed_gaps_s=c["gaps_s"])
            # Overlap independent sessions within a fixed window without
            # changing either observed waiting interval within a session.
            when = int(digest([seed, key])[:8], 16) / 2**32 * 10
            for turn, tool in enumerate(c["tools"]):
                events.append(dict(context=key, turn=turn, order_time_s=when, tool_type_after=tool,
                                   suffix=synthetic_tokens(f"{key}:{turn}", 16, seed, bank) if turn else []))
                if turn < len(c["gaps_s"]):
                    when += c["gaps_s"][turn]
        events.sort(key=lambda e: (e["order_time_s"], e["context"], e["turn"]))
        workloads.append(dict(seed=seed, mix="heldout_trace", contexts=contexts, events=events))
    audit = dict(calibration_source_sessions=len(calibration_ids), prior_evaluation_source_sessions=len(prior_ids), eligible_sessions=len(candidates),
                 evaluated_sessions=per_seed * len(seeds), overlapping_evaluated_sessions=0,
                 source_tokens_per_block=16, replay_tokens_per_source_block=2,
                 prefix_min_tokens=min_tokens, prefix_cap_tokens=max_tokens, arrival_window_s=10,
                 exclusions=dict(exclusions))
    if steps_per_session != 3:
        audit.update(steps_per_session=steps_per_session, replayed_requests=sum(len(w["events"]) for w in workloads))
    return workloads, audit
