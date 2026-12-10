"""Pilot-only policy ordering of vLLM's real, zero-reference free GPU blocks.

No installed vLLM files are changed. Only the owned engine instance is wrapped.
The pilot requires independent full-attention prefixes and a single KV group.
"""
from collections import defaultdict, deque
import heapq
import time

from statevalue.policies.baselines import BASELINE_POLICIES, ttl_expired, mean_duration_priority
from statevalue.policies.statevalue import nonnegative, predict


FULL_PREFIX_POLICY = "statevalue_full_prefix"
# Chosen before replay from the approximate lower end of the measured
# nonzero allocation-to-ready intervals. This is a heuristic bonus.
FULL_PREFIX_RESTORE_BONUS_MS = 10.0
SCORED_POLICIES = ("statevalue", "statevalue_no_size", "statevalue_fixed_probability",
                   FULL_PREFIX_POLICY, "mean_duration")


class LivePriority:
    def __init__(self, scheduler, model, costs, *, ttl_s=10, mean_waits=None, clock=time.monotonic):
        manager = scheduler.kv_cache_manager
        if manager.num_kv_cache_groups != 1:
            raise RuntimeError("Pilot supports exactly one full-attention KV group")
        self.scheduler, self.pool = scheduler, manager.block_pool
        self.model, self.costs = model, costs
        self.ttl_s = nonnegative(ttl_s, "ttl_s")
        self.mean_waits = mean_waits
        self.clock = clock
        self.policy = "lru"
        self.contexts, self.owners = {}, {}
        self.records = []
        self.hook_ms = self.policy_ms = 0.0
        self.original_allocate = self.pool.get_new_blocks
        self.original_free = scheduler._free_request
        self.pool.get_new_blocks = self.allocate
        scheduler._free_request = self.finish

    def reset(self, policy, contexts):
        if policy not in ("lru", "offload_all", *BASELINE_POLICIES, *SCORED_POLICIES):
            raise ValueError(policy)
        if policy == "mean_duration" and self.mean_waits is None:
            raise ValueError("Mean-duration baseline requires fitted wait statistics")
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
            if self.policy == FULL_PREFIX_POLICY or context.get("capture_prefix_blocks"):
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
        if self.policy in SCORED_POLICIES and count > sum(b.block_hash is None for b in blocks):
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
                else:
                    forecast_age = 0.0 if self.policy == "statevalue_fixed_probability" else elapsed
                    forecast = predict(self.model, c["tool_type"], forecast_age, c.get("previous_gap_s"))
                    probability = forecast["probability"]
                    scores[key] = probability * saving / (1.0 if self.policy == "statevalue_no_size" else size)
                    if self.policy == FULL_PREFIX_POLICY and c.get("cpu_copy"):
                        block_mib = size / (len(c["tokens"]) // self.pool.hash_block_size)
                        first_loss[key] = probability * FULL_PREFIX_RESTORE_BONUS_MS / block_mib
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
        self.records.append(dict(policy=self.policy, count=count, reordered=reordered,
                                 scores=scores, selected=selected,
                                 **({"first_loss_ms_per_mib": first_loss} if self.policy == FULL_PREFIX_POLICY else {})))
        return result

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
        if self.policy != "fixed_ttl":
            return 0
        if self.scheduler.has_requests():
            raise RuntimeError("TTL expiration requires an idle engine")
        started = time.perf_counter()
        now = self.clock()
        expired = {key for key, c in self.contexts.items()
                   if c["idle_since"] is not None and ttl_expired(now - c["idle_since"], self.ttl_s)}
        victims = {b.block_id for b in self.pool.blocks
                   if not b.is_null and b.ref_cnt == 0 and self.owner(b) in expired}
        if victims:
            self.pool.evict_blocks(victims)
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.hook_ms += elapsed_ms
        self.policy_ms += elapsed_ms
        return len(victims)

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
