"""Block-level replay of the vLLM prefix cache (statevalue.simulation.blocks)."""
import unittest

from statevalue.simulation.block_policies import oracle_hook
from statevalue.simulation.blocks import replay


def workload(events, blocks=4):
    contexts = {k: dict(tokens=[i] * (16 * blocks), tool_type="unknown") for i, k in enumerate("ABC")}
    return dict(seed=42, contexts=contexts,
                events=[dict(context=c, turn=turn, order_time_s=t, tool_type_after="Read") for c, turn, t in events])


# Three 4-block primes, then A returns. With 11 usable blocks two contexts and
# their decode blocks fit; C's prime must evict five cached blocks.
EVENTS = [("A", 0, 0.0), ("B", 0, 1.0), ("C", 0, 2.0), ("A", 1, 3.0)]


class BlockReplayTest(unittest.TestCase):
    def test_ample_capacity_hits_every_return(self):
        results, _ = replay(workload(EVENTS), num_blocks=100, cpu_tier=False)
        self.assertEqual([r["gpu_hit_tokens"] for r in results], [0, 0, 0, 64])

    def test_native_lru_evicts_the_oldest_prefix_tail_first(self):
        results, records = replay(workload(EVENTS), num_blocks=12, cpu_tier=False)
        self.assertEqual(results[-1]["gpu_hit_tokens"], 0)
        # A and B each made three calls (prefix, then two decode blocks). C's
        # prefix takes the one uncached block, A's decode block, then A3, A2.
        self.assertEqual(records[6]["count"], 4)
        self.assertEqual(records[6]["selected"], [(None, False), (None, True), ("A", True), ("A", True)])
        self.assertEqual([r["selected"] for r in records[7:9]], [[("A", True)], [("A", True)]])
        self.assertFalse(any(r["reordered"] for r in records))

    def test_scores_change_the_victim_and_persist_the_order(self):
        protect_a = lambda now, contexts: {k: (10.0 if k == "A" else 1.0)
                                           for k, c in contexts.items() if c.idle_since is not None}
        results, records = replay(workload(EVENTS), protect_a, num_blocks=12, cpu_tier=False)
        self.assertEqual(results[-1]["gpu_hit_tokens"], 64)
        # Untracked decode blocks (score 0) go first, then B from its tail.
        self.assertEqual(records[6]["selected"], [(None, False), (None, True), (None, True), ("B", True)])
        self.assertEqual([r["selected"] for r in records[7:9]], [[("B", True)], [("B", True)]])
        self.assertTrue(records[6]["reordered"])

    def test_cpu_tier_restores_the_missing_prefix_before_the_suffix(self):
        _, with_tier = replay(workload(EVENTS), num_blocks=12, cpu_tier=True)
        _, without = replay(workload(EVENTS), num_blocks=12, cpu_tier=False)
        self.assertEqual([r["count"] for r in with_tier[-4:]], [4, 1, 1, 1])
        self.assertEqual([r["count"] for r in without[-3:]], [5, 1, 1])

    def test_hook_sets_oracle_labels_and_the_previous_gap(self):
        w = workload(EVENTS + [("A", 2, 7.5)])
        seen = []
        hook = oracle_hook(w)

        def spy(position, event, contexts):
            hook(position, event, contexts)
            extra = contexts[event["context"]].extra
            seen.append((extra["oracle_next_return_s"], extra.get("last_gap_s")))
        replay(w, num_blocks=100, cpu_tier=False, before_request=spy)
        self.assertEqual(seen[0], (3.0, None))
        self.assertEqual(seen[3], (7.5, 3.0))
        self.assertEqual(seen[4], (None, 4.5))


if __name__ == "__main__":
    unittest.main()
