"""Real allocator wrapper invariants without loading a GPU model."""
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

from statevalue.cache.live_priority import FULL_PREFIX_POLICY, LivePriority
from statevalue.demos.live_recovery import invalidate_prefix_tail
from statevalue.policies.statevalue import fit


class Queue:
    def __init__(self, blocks):
        self.blocks = list(blocks)

    def get_all_free_blocks(self):
        return list(self.blocks)

    def remove(self, block):
        self.blocks.remove(block)

    def append_n(self, blocks):
        self.blocks.extend(blocks)


def fixture():
    blocks = [SimpleNamespace(block_id=i, block_hash=h, ref_cnt=0, is_null=False)
              for i, h in enumerate((None, "A", "B"))]
    queue = Queue(blocks)
    def allocate(count):
        result = queue.blocks[:count]
        del queue.blocks[:count]
        for block in result:
            block.block_hash = None
            block.ref_cnt = 1
        return result
    pool = SimpleNamespace(free_block_queue=queue, blocks=blocks, get_new_blocks=allocate)
    def evict(ids):
        for block in blocks:
            if block.block_id in ids:
                block.block_hash = None
    pool.evict_blocks = evict
    manager = SimpleNamespace(num_kv_cache_groups=1, block_pool=pool)
    scheduler = SimpleNamespace(kv_cache_manager=manager, _free_request=Mock(), has_requests=lambda: False)
    model = fit([dict(session_id=s, tool_type=t, history_bucket="missing", gap_s=g)
                 for s in ("a", "b", "c") for t, g in (("fast", 1), ("slow", 100))], min_gaps=1, min_sessions=1)
    costs = SimpleNamespace(at=lambda n: {"discard": 100, "retain": 10}, model={"kv_bytes_per_token": 1})
    control = LivePriority(scheduler, model, costs)
    contexts = dict(A=dict(tokens=[1] * 16, tool_type="fast"), B=dict(tokens=[2] * 16, tool_type="slow"))
    return control, contexts, blocks


class LivePriorityTest(unittest.TestCase):
    def test_native_lru_order_unchanged(self):
        control, contexts, blocks = fixture()
        control.reset("lru", contexts)
        ids = [b.block_id for b in control.allocate(2)]
        self.assertEqual(ids, [0, 1])
        self.assertFalse(control.records[0]["reordered"])

    def test_statevalue_changes_actual_allocator_victim(self):
        control, contexts, blocks = fixture()
        control.reset("statevalue", contexts)
        for context in control.contexts.values():
            context["idle_since"] = time.monotonic()
        control.owners = {1: ("A", "A"), 2: ("B", "B")}
        ids = [b.block_id for b in control.allocate(2)]
        self.assertEqual(ids, [0, 2])
        self.assertEqual(blocks[1].ref_cnt, 0)
        self.assertTrue(control.records[0]["reordered"])

    def test_size_ablation_changes_victim_with_same_probability(self):
        for policy, victim in (("statevalue", "B"), ("statevalue_no_size", "A")):
            with self.subTest(policy=policy):
                control, contexts, _ = fixture()
                control.clock = lambda: 0.0
                contexts["B"].update(tokens=[2] * 32, tool_type="fast")
                control.costs.at = lambda n: {"retain": 10, "offload": 20 if n == 16 else 25}
                control.reset(policy, contexts)
                for context in control.contexts.values():
                    context.update(idle_since=0.0, cpu_copy=True)
                control.owners = {1: ("A", "A"), 2: ("B", "B")}
                control.allocate(2)
                self.assertEqual(control.records[0]["selected"][1]["context"], victim)

    def test_fixed_probability_uses_tool_specific_age_zero_lookup(self):
        for policy, victim, ages in (
            ("statevalue", "A", [10.0, 0.0]),
            ("statevalue_fixed_probability", "B", [0.0, 0.0]),
        ):
            with self.subTest(policy=policy):
                control, contexts, _ = fixture()
                control.clock = lambda: 10.0
                control.reset(policy, contexts)
                control.contexts["A"]["idle_since"] = 0.0
                control.contexts["B"]["idle_since"] = 10.0
                control.owners = {1: ("A", "A"), 2: ("B", "B")}
                probabilities = {("fast", 0.0): 0.9, ("fast", 10.0): 0.1,
                                 ("slow", 0.0): 0.5}
                with patch("statevalue.cache.live_priority.predict",
                           side_effect=lambda model, tool, age, history: {
                               "probability": probabilities[(tool, age)]}) as predict:
                    control.allocate(2)
                self.assertEqual(control.records[0]["selected"][1]["context"], victim)
                self.assertEqual([(c.args[1], c.args[2]) for c in predict.call_args_list],
                                 list(zip(("fast", "slow"), ages)))

    def test_full_prefix_bonus_is_charged_once_in_a_block_batch(self):
        control, _, _ = fixture()
        blocks = [SimpleNamespace(block_id=i, block_hash=h)
                  for i, h in enumerate((None, "A0", "B0", "C0", "A1", "B1"))]
        control.contexts = {
            "A": dict(captured_prefix_blocks=(4, 1)),
            "B": dict(captured_prefix_blocks=(5, 2)),
            "C": dict(captured_prefix_blocks=(3, 6)),
        }
        control.owners = {b.block_id: (b.block_hash, b.block_hash[0]) for b in blocks[1:]}
        scores = dict(A=1, B=2, C=3)
        bonuses = dict(A=10, B=10, C=10)
        ordered = control.order_with_first_loss(blocks, 4, scores, bonuses)
        # First consume blank capacity and the already incomplete C prefix.
        # After the first A eviction, its other block loses the bonus.
        self.assertEqual([b.block_id for b in ordered[:4]], [0, 3, 1, 4])

    def test_full_prefix_bonus_changes_allocator_victim(self):
        for policy, victim in (("statevalue", 1), (FULL_PREFIX_POLICY, 2)):
            with self.subTest(policy=policy):
                control, contexts, _ = fixture()
                control.pool.hash_block_size = 16
                control.clock = lambda: 0.0
                control.costs.at = lambda length: {"retain": 10, "offload": 20 if length == 16 else 18}
                contexts["B"].update(tokens=[2] * 32, tool_type="fast")
                contexts["A"]["tool_type"] = "slow"
                control.reset(policy, contexts)
                for c in control.contexts.values():
                    c.update(idle_since=0.0, cpu_copy=True)
                control.contexts["A"]["captured_prefix_blocks"] = (1,)
                control.contexts["B"]["captured_prefix_blocks"] = (2, 4)
                control.owners = {1: ("A", "A"), 2: ("B", "B")}
                self.assertEqual([b.block_id for b in control.allocate(2)], [0, victim])

    def test_fixed_ttl_invalidates_only_expired_idle_prefixes(self):
        control, contexts, blocks = fixture()
        control.reset("fixed_ttl", contexts)
        control.contexts["A"]["idle_since"] = 5.0
        control.contexts["B"]["idle_since"] = 0.0
        control.owners = {1: ("A", "A"), 2: ("B", "B")}
        control.clock = lambda: 9.999
        self.assertEqual(control.expire_idle_prefixes(), 0)
        control.clock = lambda: 10.0
        self.assertEqual(control.expire_idle_prefixes(), 1)
        self.assertEqual([b.block_hash for b in blocks], [None, "A", None])
        self.assertEqual(control.expire_idle_prefixes(), 0)

    def test_mean_duration_allocator_evicts_slower_context(self):
        control, contexts, _ = fixture()
        control.mean_waits = {"pooled_s": 5, "by_tool_s": {"fast": 1, "slow": 20}}
        control.reset("mean_duration", contexts)
        for context in control.contexts.values():
            context["idle_since"] = time.monotonic()
        control.owners = {1: ("A", "A"), 2: ("B", "B")}
        self.assertEqual([b.block_id for b in control.allocate(2)], [0, 2])

    def test_active_blocks_never_reordered(self):
        control, contexts, blocks = fixture()
        control.reset("statevalue", contexts)
        blocks[1].ref_cnt = 1
        with self.assertRaises(RuntimeError):
            control.allocate(1)

    def test_stale_ownership_does_not_survive_block_reuse(self):
        control, contexts, blocks = fixture()
        control.reset("statevalue", contexts)
        control.owners = {1: ("old-hash", "A")}
        self.assertIsNone(control.owner(blocks[1]))

    def test_shared_headers_refused(self):
        control, contexts, blocks = fixture()
        contexts["B"]["tokens"] = contexts["A"]["tokens"]
        with self.assertRaises(ValueError):
            control.reset("statevalue", contexts)

    def test_cpu_copy_changes_retention_alternative(self):
        control, contexts, blocks = fixture()
        control.costs.at = lambda n: {"discard": 100, "retain": 10, "offload": 20}
        control.reset("statevalue", contexts)
        for context in control.contexts.values():
            context["idle_since"] = time.monotonic()
        control.contexts["A"]["cpu_copy"] = True
        control.owners = {1: ("A", "A"), 2: ("B", "B")}
        self.assertEqual([b.block_id for b in control.allocate(2)], [0, 1])
        self.assertEqual(control.records[0]["selected"][1]["release_action"], "offload_existing_cpu")

    def test_restore_sweep_invalidates_tail_in_captured_order(self):
        control, contexts, blocks = fixture()
        control.pool.hash_block_size = 16
        contexts["A"].update(tokens=[1] * 32, cpu_copy=True, captured_prefix_blocks=(2, 1))
        control.reset("lru", {"A": contexts["A"]})
        control.owners = {1: ("A", "A"), 2: ("B", "A")}
        self.assertEqual(invalidate_prefix_tail(control, "A", 0), 0)
        self.assertEqual(invalidate_prefix_tail(control, "A", 16), 1)
        self.assertEqual([b.block_hash for b in blocks], [None, None, "B"])
        self.assertEqual(control.residency(), {"A": 16})

    def test_always_offload_requires_confirmed_cpu_copy(self):
        control, contexts, blocks = fixture()
        control.reset("offload_all", contexts)
        control.owners = {1: ("A", "A"), 2: ("B", "B")}
        with self.assertRaises(RuntimeError):
            control.offload_all()
        for context in control.contexts.values():
            context["cpu_copy"] = True
        result = control.offload_all()
        self.assertEqual(result["offload_invalidated_blocks"], 2)
        self.assertTrue(all(b.block_hash is None for b in blocks))

    def test_always_offload_rejects_active_block(self):
        control, contexts, blocks = fixture()
        control.reset("offload_all", contexts)
        blocks[1].ref_cnt = 1
        with self.assertRaises(RuntimeError):
            control.offload_all()


if __name__ == "__main__":
    unittest.main()
