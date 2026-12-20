"""Real allocator wrapper invariants without loading a GPU model."""
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

from statevalue.cache.live_priority import FULL_PREFIX_POLICY, MARGINAL_POLICY, ORACLE_NO_END_POLICY, ORACLE_POLICY, SCORING_ONLY_POLICY, SEQUENCE_POLICIES, TAIL_FIX_POLICY, LivePriority
from statevalue.policies.sequence_model import NO_TOOL, SequenceModel, sequence_score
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

    def prepend_n(self, blocks):
        self.blocks[:0] = blocks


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

    def test_scoring_only_computes_same_scores_and_keeps_native_victim(self):
        scores = {}
        for policy, expected in ((SCORING_ONLY_POLICY, [0, 1]), ("statevalue", [0, 2])):
            control, contexts, _ = fixture()
            control.clock = lambda: 0.0
            control.reset(policy, contexts)
            for context in control.contexts.values():
                context["idle_since"] = 0.0
            control.owners = {1: ("A", "A"), 2: ("B", "B")}

            self.assertEqual([block.block_id for block in control.allocate(2)], expected)
            record = control.records[0]
            self.assertEqual(record["reordered"], policy == "statevalue")
            self.assertEqual(set(record["scores"]), {"A", "B"})
            scores[policy] = record["scores"]
        self.assertEqual(scores[SCORING_ONLY_POLICY], scores["statevalue"])

    def test_oracle_uses_the_same_horizon_without_probability_lookup(self):
        for later_return in (20.5, None, 9.0):
            with self.subTest(later_return=later_return):
                control, contexts, _ = fixture()
                control.clock = lambda: 10.0
                control.reset(ORACLE_POLICY, contexts)
                control.contexts["A"].update(idle_since=0.0, oracle_next_return_s=20.0)
                control.contexts["B"].update(idle_since=0.0, oracle_next_return_s=later_return)
                control.owners = {1: ("A", "A"), 2: ("B", "B")}

                with patch("statevalue.cache.live_priority.predict") as forecast:
                    victims = control.allocate(2)
                forecast.assert_not_called()
                self.assertEqual([block.block_id for block in victims], [0, 2])
                self.assertEqual(control.records[0]["scores"], {"A": 90 * 2**20 / 16, "B": 0.0})

    def test_no_end_oracle_forecasts_only_after_the_final_request(self):
        control, contexts, _ = fixture()
        control.clock = lambda: 10.0
        control.reset(ORACLE_NO_END_POLICY, contexts)
        control.contexts["A"].update(idle_since=0.0, oracle_next_return_s=20.0)
        control.contexts["B"].update(idle_since=0.0, oracle_next_return_s=None)
        control.owners = {1: ("A", "A"), 2: ("B", "B")}

        with patch("statevalue.cache.live_priority.predict", return_value={"probability": 0.5}) as forecast:
            control.allocate(2)
        self.assertEqual(forecast.call_count, 1)
        self.assertEqual(forecast.call_args.args[1], contexts["B"]["tool_type"])
        scores = control.records[0]["scores"]
        self.assertEqual(scores["A"], 90 * 2**20 / 16)
        self.assertEqual(scores["B"], 0.5 * scores["A"])

    def test_noisy_oracle_flips_labels_below_epsilon_only(self):
        for draw, expected_a in ((0.05, 0.0), (0.15, 90 * 2**20 / 16)):
            with self.subTest(draw=draw):
                control, contexts, _ = fixture()
                control.clock = lambda: 10.0
                control.reset("statevalue_oracle_eps10", contexts)
                control.contexts["A"].update(idle_since=0.0, oracle_next_return_s=20.0, oracle_noise_u=draw)
                control.contexts["B"].update(idle_since=0.0, oracle_next_return_s=30.0, oracle_noise_u=0.9)
                control.owners = {1: ("A", "A"), 2: ("B", "B")}
                with patch("statevalue.cache.live_priority.predict") as forecast:
                    control.allocate(2)
                forecast.assert_not_called()
                self.assertEqual(control.records[0]["scores"], {"A": expected_a, "B": 0.0})

    def test_marginal_exchange_protects_only_an_intact_prefix(self):
        for already_missing in (False, True):
            with self.subTest(already_missing=already_missing):
                control, contexts, blocks = fixture()
                control.pool.hash_block_size = 16
                control.clock = lambda: 0.0
                if already_missing:
                    contexts["A"]["tokens"] *= 2
                control.reset(MARGINAL_POLICY, contexts)
                for key, block_id in (("A", 1), ("B", 2)):
                    control.contexts[key].update(
                        idle_since=0.0, cpu_copy=True, captured_prefix_blocks=(block_id,),
                    )
                control.owners = {1: ("A", "A"), 2: ("B", "B")}
                if already_missing:
                    blocks.append(SimpleNamespace(block_id=3, block_hash="new hash", ref_cnt=1, is_null=False))
                    control.contexts["A"]["captured_prefix_blocks"] = (1, 3)
                allocated = control.allocate(2)
                self.assertEqual([block.block_id for block in allocated], [0, 1 if already_missing else 2])
                self.assertEqual(control.records[0]["reordered"], not already_missing)

    def test_marginal_audit_reports_counterfactual_without_changing_victim(self):
        control, contexts, _ = fixture()
        control.pool.hash_block_size = 16
        control.clock = lambda: 0.0
        control.marginal_min_saving_ms = 25.0
        control.marginal_audit = True
        control.reset(MARGINAL_POLICY, contexts)
        for key, block_id in (("A", 1), ("B", 2)):
            control.contexts[key].update(idle_since=0.0, cpu_copy=True, captured_prefix_blocks=(block_id,))
        control.owners = {1: ("A", "A"), 2: ("B", "B")}

        self.assertEqual([block.block_id for block in control.allocate(2)], [0, 1])
        audit = control.records[0]["marginal_audit"]
        self.assertFalse(audit["configured"]["exchange"])
        self.assertEqual(audit["configured"]["counts"]["feasible_pairs_below_threshold"], 1)
        self.assertTrue(audit["zero_threshold"]["exchange"])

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
                           side_effect=lambda model, tool, age, history, **kw: {
                               "probability": probabilities[(tool, age)]}) as predict:
                    control.allocate(2)
                self.assertEqual(control.records[0]["selected"][1]["context"], victim)
                self.assertEqual([(c.args[1], c.args[2]) for c in predict.call_args_list],
                                 list(zip(("fast", "slow"), ages)))

    def test_tail_fix_keeps_last_landmark_beyond_the_age_grid(self):
        # A has waited 500 s, past the last landmark; B has just gone idle.
        for policy, tail in (("statevalue", "constant"), (TAIL_FIX_POLICY, "last")):
            with self.subTest(policy=policy):
                control, contexts, _ = fixture()
                control.clock = lambda: 500.0
                control.reset(policy, contexts)
                control.contexts["A"]["idle_since"] = 0.0
                control.contexts["B"]["idle_since"] = 500.0
                control.owners = {1: ("A", "A"), 2: ("B", "B")}
                with patch("statevalue.cache.live_priority.predict",
                           side_effect=lambda model, tool, age, history, tail: {"probability": 0.5}) as predict:
                    control.allocate(2)
                self.assertEqual({c.kwargs["tail"] for c in predict.call_args_list}, {tail})

    def test_sequence_policy_needs_a_model_and_evicts_the_slow_context(self):
        control, contexts, _ = fixture()
        with self.assertRaises(ValueError):
            control.reset("statevalue_seq", contexts)
        control.sequence_model = SequenceModel(
            {f"s{i}": [["fast", 1.0], ["fast", 1.0], ["slow", 100.0], [NO_TOOL, None]] for i in range(20)})
        control.reset("statevalue_seq", contexts)
        control.clock = lambda: 10.0
        for context in control.contexts.values():
            context["idle_since"] = 10.0
        control.owners = {1: ("A", "A"), 2: ("B", "B")}
        self.assertEqual([b.block_id for b in control.allocate(2)], [0, 2])
        scores = control.records[0]["scores"]
        self.assertGreater(scores["A"], scores["B"])
        self.assertAlmostEqual(scores["A"], sequence_score(control.sequence_model, SEQUENCE_POLICIES["statevalue_seq"],
                                                           "fast", 0.0, None, 90, 16 / 2**20))

    def test_sequence_policy_reads_the_previous_gap_and_reply_without_tools(self):
        control, contexts, _ = fixture()
        control.sequence_model = SequenceModel(
            {f"s{i}": [["fast", 0.5], ["fast", 0.5], ["fast", 40.0], ["fast", 40.0], [NO_TOOL, None]] for i in range(20)})
        control.reset("statevalue_seq", contexts)
        control.clock = lambda: 1.0
        for key, gap in (("A", 0.5), ("B", 40.0)):
            control.contexts[key].update(idle_since=1.0, tool_type="fast", last_gap_s=gap)
        control.owners = {1: ("A", "A"), 2: ("B", "B")}
        control.allocate(2)
        fast_pace = control.records[-1]["scores"]
        self.assertGreater(fast_pace["A"], fast_pace["B"])
        control.contexts["A"]["tool_type"] = NO_TOOL
        control.records.clear()
        control.allocate(1)
        self.assertLess(control.records[-1]["scores"]["A"], fast_pace["A"])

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

    def test_adaptive_ttl_expires_each_prefix_at_its_tool_ttl(self):
        control, contexts, blocks = fixture()
        with self.assertRaises(ValueError):
            control.reset("adaptive_ttl", contexts)
        control.adaptive_ttls = {"quantile": 0.8, "pooled_s": 50, "by_tool_s": {"fast": 2, "slow": 30}}
        control.reset("adaptive_ttl", contexts)
        control.contexts["A"]["idle_since"] = 0.0
        control.contexts["B"]["idle_since"] = 0.0
        control.owners = {1: ("A", "A"), 2: ("B", "B")}
        control.clock = lambda: 1.999
        self.assertEqual(control.expire_idle_prefixes(), 0)
        control.clock = lambda: 2.0
        self.assertEqual(control.expire_idle_prefixes(), 1)
        self.assertEqual([b.block_hash for b in blocks], [None, None, "B"])
        control.clock = lambda: 29.9
        self.assertEqual(control.expire_idle_prefixes(), 0)
        control.contexts["B"]["tool_type"] = "unseen"
        self.assertEqual(control.expire_idle_prefixes(), 0)
        control.clock = lambda: 50.0
        self.assertEqual(control.expire_idle_prefixes(), 1)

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
