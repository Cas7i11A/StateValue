"""Policy ordering of vLLM's zero-reference free GPU blocks (the live eviction hook).

No installed vLLM files are changed. Only the owned engine instance is wrapped.
The pilot requires independent full-attention prefixes and a single KV group.
"""
from collections import Counter, defaultdict, deque
import heapq
import time

from statevalue.policies.baselines import (ADAPTIVE_TTL_POLICY, LIVE_BASELINE_POLICIES, TTL_POLICIES,
                                          adaptive_ttl_s, ttl_expired, mean_duration_priority)
from statevalue.policies.sequence_model import sequence_score
from statevalue.policies.statevalue import nonnegative, predict


FULL_PREFIX_POLICY = "statevalue_full_prefix"
SCORING_ONLY_POLICY = "statevalue_score_only"
# Same as statevalue, but beyond the last landmark age (120 s) it keeps the
# last landmark's probability instead of falling back to the pooled base rate.
TAIL_FIX_POLICY = "statevalue_tail_fix"
ORACLE_POLICY = "statevalue_oracle"
# Oracle return times within a session, but no knowledge of session end:
# after a context's final replayed request it falls back to the fitted forecast.
ORACLE_NO_END_POLICY = "statevalue_oracle_no_end"
# No-end oracle labels flipped with probability epsilon. One uniform draw per
# request (seed, session, position) is shared across epsilons, so flips are nested.
ORACLE_NOISE = {"statevalue_oracle_eps10": 0.1, "statevalue_oracle_eps20": 0.2,
                "statevalue_oracle_eps30": 0.3}
ORACLE_POLICIES = (ORACLE_POLICY, ORACLE_NO_END_POLICY, *ORACLE_NOISE)
# Return estimate from the sequence-calibrated model (no-tool responses, session
# pace, continuous elapsed time, session ends), times recovery saving per MiB.
# Form: (estimate kind, horizon or discount time constant in s, value exponent).
# Form chosen on development cohorts only (experiments/live_policy_chains/README.md).
SEQUENCE_POLICIES = {"statevalue_seq": ("disc", 2.0, 1.0)}
MARGINAL_POLICY = "statevalue_marginal"
MARGINAL_WINDOW_BLOCKS = 32
MARGINAL_MIN_SAVING_MS = 1.0
MARGINAL_RESTORE_ENTRY_MS = 12.0
MARGINAL_RESTORE_MS_PER_TOKEN = 4.0 / 4096
MARGINAL_AUDIT_WINDOWS = (128, 256)
# Chosen before replay from the approximate lower end of the measured
# nonzero allocation-to-ready intervals. This is a heuristic bonus.
FULL_PREFIX_RESTORE_BONUS_MS = 10.0
SCORED_POLICIES = ("statevalue", "statevalue_no_size", "statevalue_fixed_probability", TAIL_FIX_POLICY,
                   FULL_PREFIX_POLICY, SCORING_ONLY_POLICY, ORACLE_POLICY, ORACLE_NO_END_POLICY, *ORACLE_NOISE, "mean_duration",
                   *SEQUENCE_POLICIES)


class LivePriority:
    def __init__(self, scheduler, model, costs, *, ttl_s=10, mean_waits=None, adaptive_ttls=None, clock=time.monotonic,
                 sequence_model=None, marginal_window_blocks=MARGINAL_WINDOW_BLOCKS,
                 marginal_min_saving_ms=MARGINAL_MIN_SAVING_MS, marginal_audit=False):
        manager = scheduler.kv_cache_manager
        if manager.num_kv_cache_groups != 1:
            raise RuntimeError("Pilot supports exactly one full-attention KV group")
        self.scheduler, self.pool = scheduler, manager.block_pool
        self.model, self.costs = model, costs
        self.ttl_s = nonnegative(ttl_s, "ttl_s")
        self.mean_waits = mean_waits
        self.adaptive_ttls = adaptive_ttls
        self.sequence_model = sequence_model
        self.clock = clock
        if marginal_window_blocks < 1:
            raise ValueError("Marginal window must be positive")
        self.marginal_window_blocks = marginal_window_blocks
        self.marginal_min_saving_ms = nonnegative(marginal_min_saving_ms, "marginal minimum saving")
        self.marginal_audit = marginal_audit
        self.policy = "lru"
        self.contexts, self.owners = {}, {}
        self.records = []
        self.hook_ms = self.policy_ms = 0.0
        self.original_allocate = self.pool.get_new_blocks
        self.original_free = scheduler._free_request
        self.pool.get_new_blocks = self.allocate
        scheduler._free_request = self.finish

    def reset(self, policy, contexts):
        if policy not in ("lru", "offload_all", MARGINAL_POLICY, *LIVE_BASELINE_POLICIES, *SCORED_POLICIES):
            raise ValueError(policy)
        if policy == "mean_duration" and self.mean_waits is None:
            raise ValueError("Mean-duration baseline requires fitted wait statistics")
        if policy == ADAPTIVE_TTL_POLICY and self.adaptive_ttls is None:
            raise ValueError("Adaptive TTL baseline requires fitted per-tool TTLs")
        if policy in SEQUENCE_POLICIES and self.sequence_model is None:
            raise ValueError("Sequence policy requires a fitted sequence model")
        if self.scheduler.has_requests():
            raise RuntimeError("Reset requires an idle owned engine")
        headers = [tuple(c["tokens"][:16]) for c in contexts.values()]
        if len(set(headers)) != len(headers):
            raise ValueError("Shared prefix blocks are outside this minimal pilot")
        self.policy = policy
        self.contexts = {k: dict(v, idle_since=None) for k, v in contexts.items()}
        self.owners.clear()
        self.records.clear()
        self.hook_ms = self.policy_ms = 0.0

    def finish(self, request, *args, **kwargs):
        tokens = request.prompt_token_ids
        match = next((k for k, c in self.contexts.items()
                      if tuple(tokens[:16]) == tuple(c["tokens"][:16])), None)
        if match is not None:
            context = self.contexts[match]
            blocks = self.scheduler.kv_cache_manager.get_blocks(request.request_id).blocks[0]
            if len(blocks) < len(context["tokens"]) // 16:
                raise RuntimeError("Missing computed prefix blocks")
            prefix_blocks = blocks[:len(context["tokens"]) // 16]
            if self.policy in (FULL_PREFIX_POLICY, MARGINAL_POLICY) or context.get("capture_prefix_blocks"):
                context["captured_prefix_blocks"] = tuple(b.block_id for b in prefix_blocks)
            for block in prefix_blocks:
                if block.is_null or block.block_hash is None:
                    raise RuntimeError("Pilot requires fully cached prefix blocks")
                existing = self.owners.get(block.block_id)
                if existing and existing[0] == block.block_hash and existing[1] != match:
                    raise RuntimeError("Shared cached block detected")
                self.owners[block.block_id] = (block.block_hash, match)
            context["tool_type"] = context.pop("tool_type_after", context["tool_type"])
            context["idle_since"] = self.clock()
        return self.original_free(request, *args, **kwargs)

    def owner(self, block):
        record = self.owners.get(block.block_id)
        return record[1] if record and record[0] == block.block_hash else None

    def allocate(self, count):
        started = time.perf_counter()
        queue = self.pool.free_block_queue
        blocks = queue.get_all_free_blocks()
        if any(b.ref_cnt != 0 or b.is_null for b in blocks):
            raise RuntimeError("Free queue contains protected/invalid block")
        reordered = False
        scores = {}
        first_loss = {}
        audit = None
        if self.policy == MARGINAL_POLICY and count > sum(b.block_hash is None for b in blocks):
            decision_started = time.perf_counter()
            now = self.clock()
            if self.marginal_audit:
                audit = self.audit_marginal_exchanges(blocks, count, now)
            ordered, scores = self.order_by_marginal_cost(
                blocks, count, now, self.marginal_window_blocks, self.marginal_min_saving_ms,
                audit["configured"]["counts"] if audit is not None else None,
            )
            if ordered is not blocks:
                # Rewrite the selected prefix of the free queue, preserving the residual order.
                selected = ordered[:count]
                for block in selected:
                    queue.remove(block)
                queue.prepend_n(selected)
                blocks = ordered
                reordered = True
            self.policy_ms += (time.perf_counter() - decision_started) * 1000
        elif self.policy in SCORED_POLICIES and count > sum(b.block_hash is None for b in blocks):
            decision_started = time.perf_counter()
            now = self.clock()
            for key, c in self.contexts.items():
                if c["idle_since"] is None:
                    continue
                elapsed = now - c["idle_since"]
                recovery = self.costs.at(len(c["tokens"]))
                fallback = "offload" if c.get("cpu_copy", False) else "discard"
                saving = recovery[fallback] - recovery["retain"]
                size = len(c["tokens"]) * self.costs.model["kv_bytes_per_token"] / 2**20
                if self.policy == "mean_duration":
                    scores[key] = mean_duration_priority(self.mean_waits, c["tool_type"], saving, size)
                elif self.policy in SEQUENCE_POLICIES:
                    # last_gap_s is the session's previous completed gap, set by the runner.
                    scores[key] = sequence_score(self.sequence_model, SEQUENCE_POLICIES[self.policy], c["tool_type"],
                                                 elapsed, c.get("last_gap_s"), saving, size)
                else:
                    next_return = c.get("oracle_next_return_s")
                    if self.policy == ORACLE_POLICY or (self.policy in (ORACLE_NO_END_POLICY, *ORACLE_NOISE)
                                                        and next_return is not None):
                        probability = float(next_return is not None
                                            and 0.0 <= next_return - now <= self.model["horizon_s"])
                        if c.get("oracle_noise_u", 1.0) < ORACLE_NOISE.get(self.policy, 0.0):
                            probability = 1.0 - probability
                    else:
                        forecast_age = 0.0 if self.policy == "statevalue_fixed_probability" else elapsed
                        forecast = predict(self.model, c["tool_type"], forecast_age, c.get("previous_gap_s"),
                                           tail="last" if self.policy == TAIL_FIX_POLICY else "constant")
                        probability = forecast["probability"]
                    scores[key] = probability * saving / (1.0 if self.policy == "statevalue_no_size" else size)
                    if self.policy == FULL_PREFIX_POLICY and c.get("cpu_copy"):
                        block_mib = size / (len(c["tokens"]) // self.pool.hash_block_size)
                        first_loss[key] = probability * FULL_PREFIX_RESTORE_BONUS_MS / block_mib
            if self.policy != SCORING_ONLY_POLICY:
                # Stable sorting preserves native tail-first order within each prefix.
                if self.policy == FULL_PREFIX_POLICY:
                    ordered = self.order_with_first_loss(blocks, count, scores, first_loss)
                else:
                    ordered = sorted(blocks, key=lambda b: float("-inf") if b.block_hash is None
                                     else scores.get(self.owner(b), 0.0))
                if [b.block_id for b in ordered] != [b.block_id for b in blocks]:
                    for block in blocks:
                        queue.remove(block)
                    queue.append_n(ordered)
                    blocks = ordered
                    reordered = True
            self.policy_ms += (time.perf_counter() - decision_started) * 1000
        selected = []
        for block in blocks[:count]:
            owner = self.owner(block)
            action = ("offload_existing_cpu" if self.contexts[owner].get("cpu_copy", False)
                      else "discard") if owner is not None else "untracked"
            selected.append(dict(block_id=block.block_id, cached=block.block_hash is not None,
                                 context=owner, release_action=action))
        self.hook_ms += (time.perf_counter() - started) * 1000
        result = self.original_allocate(count)
        if [b.block_id for b in result] != [b["block_id"] for b in selected]:
            raise RuntimeError("Native allocator did not use the selected free blocks")
        record = dict(policy=self.policy, count=count, reordered=reordered, scores=scores, selected=selected)
        if self.policy == FULL_PREFIX_POLICY:
            record["first_loss_ms_per_mib"] = first_loss
        if audit is not None:
            audit["configured"]["exchange"] = reordered
            record["marginal_audit"] = audit
        self.records.append(record)
        return result

    def audit_marginal_exchanges(self, blocks, count, now):
        """Probe alternative settings against the current queue without modifying it."""
        audit = {"configured": {"counts": Counter()}}
        settings = {f"window_{width}": (width, self.marginal_min_saving_ms)
                    for width in MARGINAL_AUDIT_WINDOWS}
        settings["zero_threshold"] = (self.marginal_window_blocks, 0.0)
        for name, (width, minimum) in settings.items():
            counts = Counter()
            ordered, _ = self.order_by_marginal_cost(blocks, count, now, width, minimum, counts)
            audit[name] = {"counts": counts, "exchange": ordered is not blocks}
        return audit

    def order_by_marginal_cost(self, blocks, count, now, window_blocks, min_saving_ms, diagnostics=None):
        """Try one local exchange that keeps an intact prefix entirely on GPU."""
        initial = blocks[:count]
        owners = Counter(self.owner(block) for block in initial)
        boundary = defaultdict(list)
        reserve = defaultdict(list)
        for block in initial[-window_blocks:]:
            boundary[self.owner(block)].append(block)
        for block in blocks[count:count + window_blocks]:
            reserve[self.owner(block)].append(block)
        if diagnostics is not None:
            diagnostics["victim_groups_outside_window"] = sum(
                owner is not None and len(boundary.get(owner, ())) < size for owner, size in owners.items()
            )
        probability, missing = {}, {}
        for owner in (boundary.keys() | reserve.keys()) - {None}:
            context = self.contexts[owner]
            captured = context.get("captured_prefix_blocks")
            if not captured or not context.get("cpu_copy") or context["idle_since"] is None:
                continue
            missing[owner] = sum(self.owner(self.pool.blocks[index]) != owner for index in captured)
            probability[owner] = predict(self.model, context["tool_type"], now - context["idle_since"],
                                         context.get("previous_gap_s"))["probability"]

        block_cost = self.pool.hash_block_size * MARGINAL_RESTORE_MS_PER_TOKEN
        best_gain = min_saving_ms
        best_exchange = None
        for owner, protected in boundary.items():
            if owner is None or len(protected) != owners[owner]:
                continue
            if owner not in probability or missing[owner]:
                if diagnostics is not None:
                    diagnostics["victim_groups_partial" if owner in missing else "victim_groups_unavailable"] += 1
                continue
            saved = probability[owner] * (MARGINAL_RESTORE_ENTRY_MS + len(protected) * block_cost)
            for recipient, available in reserve.items():
                if recipient == owner or recipient not in probability:
                    continue
                if len(available) < len(protected):
                    if diagnostics is not None:
                        diagnostics["recipient_pairs_too_small"] += 1
                    continue
                creates_restore = not (missing[recipient] or owners[recipient])
                cost = probability[recipient] * (creates_restore * MARGINAL_RESTORE_ENTRY_MS
                                                 + len(protected) * block_cost)
                gain = saved - cost
                if diagnostics is not None:
                    outcome = "no_gain" if gain <= 0 else "below_threshold" if gain <= min_saving_ms else "above_threshold"
                    diagnostics[f"feasible_pairs_{outcome}"] += 1
                if gain > best_gain:
                    best_gain = gain
                    best_exchange = protected, available[:len(protected)]
        if best_exchange is None:
            return blocks, probability
        protected, replacements = best_exchange
        protected_ids = {block.block_id for block in protected}
        selected = [block for block in initial if block.block_id not in protected_ids] + replacements
        selected_ids = {block.block_id for block in selected}
        return selected + [block for block in blocks if block.block_id not in selected_ids], probability

    def order_with_first_loss(self, blocks, count, scores, first_loss):
        """Pay the bonus only on the first eviction from a complete prefix."""
        groups = defaultdict(deque)
        for index, block in enumerate(blocks):
            key = ("blank", None) if block.block_hash is None else ("cached", self.owner(block))
            groups[key].append((index, block))

        heap = []
        for key, queue in groups.items():
            kind, owner = key
            score = float("-inf") if kind == "blank" else scores.get(owner, 0.0)
            bonus = 0.0
            if owner in first_loss:
                captured = self.contexts[owner].get("captured_prefix_blocks", ())
                if captured and set(captured) == {block.block_id for _, block in queue}:
                    bonus = first_loss[owner]
            heapq.heappush(heap, (score + bonus, queue[0][0], key, score))

        selected = []
        for _ in range(count):
            _, _, key, score = heapq.heappop(heap)
            queue = groups[key]
            selected.append(queue.popleft()[1])
            if queue:
                heapq.heappush(heap, (score, queue[0][0], key, score))
        chosen = {b.block_id for b in selected}
        return selected + [b for b in blocks if b.block_id not in chosen]

    def expire_idle_prefixes(self):
        """Invalidate expired prefix entries before the next cache lookup."""
        if self.policy not in TTL_POLICIES:
            return 0
        if self.scheduler.has_requests():
            raise RuntimeError("TTL expiration requires an idle engine")
        started = time.perf_counter()
        now = self.clock()
        expired = {key for key, c in self.contexts.items()
                   if c["idle_since"] is not None and ttl_expired(now - c["idle_since"], self.ttl_for(c))}
        victims = {b.block_id for b in self.pool.blocks
                   if not b.is_null and b.ref_cnt == 0 and self.owner(b) in expired}
        if victims:
            self.pool.evict_blocks(victims)
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.hook_ms += elapsed_ms
        self.policy_ms += elapsed_ms
        return len(victims)

    def ttl_for(self, context):
        if self.policy == ADAPTIVE_TTL_POLICY:
            return adaptive_ttl_s(self.adaptive_ttls, context["tool_type"])
        return self.ttl_s

    def residency(self):
        counts = {k: 0 for k in self.contexts}
        for block in self.pool.blocks:
            owner = self.owner(block)
            if owner is not None:
                counts[owner] += 16
        return counts

    def offload_all(self):
        """Drop idle GPU lookup entries only after confirmed CPU storage."""
        if self.scheduler.has_requests():
            raise RuntimeError("Offload requires an idle engine")
        blocks = [b for b in self.pool.blocks if b.block_hash is not None and not b.is_null]
        if any(b.ref_cnt != 0 for b in blocks):
            raise RuntimeError("Cannot offload an active GPU block")
        for block in blocks:
            owner = self.owner(block)
            if owner is not None and not self.contexts[owner].get("cpu_copy", False):
                raise RuntimeError("Cannot offload without a confirmed CPU prefix copy")
        started = time.perf_counter()
        self.pool.evict_blocks({b.block_id for b in blocks})
        if any(b.block_hash is not None for b in blocks):
            raise RuntimeError("GPU invalidation did not complete")
        return dict(offload_control_ms=(time.perf_counter() - started) * 1000,
                    offload_invalidated_blocks=len(blocks))

    def close(self):
        self.pool.get_new_blocks = self.original_allocate
        self.scheduler._free_request = self.original_free
