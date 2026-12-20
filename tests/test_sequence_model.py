"""Sequence-calibrated return model: estimates, features and shrinkage."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from statevalue.policies.sequence_model import (EPS, NO_TOOL, Group, SequenceModel, pace_bucket, sequence_score,
                                                sequences)


def brute_p(gaps, ends, t, h):
    risk = [g for g in gaps if g > t]
    return sum(g <= t + h for g in risk) / (len(risk) + ends)


def brute_disc(gaps, ends, t, tau):
    risk = [g for g in gaps if g > t]
    return sum(math.exp(-(g - t) / tau) for g in risk) / (len(risk) + ends)


def agent_sessions(n=40):
    # A fast tool loop, a reply without tool calls, a slow human turn, then the session ends.
    return {f"s{i}": [["Read", 1.0], ["Read", 1.0], ["Edit", 1.0], [NO_TOOL, 200.0], ["Read", 1.0], [NO_TOOL, None]]
            for i in range(n)}


class GroupTest(unittest.TestCase):
    def test_estimates_match_brute_force_and_count_ends_as_never(self):
        group = Group()
        group.gaps, group.ends = sorted([0.5, 1, 2, 2, 5, 30, 300]), 3
        for t in (0, 0.5, 1.5, 4, 29, 299):
            for h in (1, 10):
                self.assertAlmostEqual(group.p(t, h)[0], brute_p(group.gaps, 3, t, h))
            for tau in (1, 10):
                self.assertAlmostEqual(group.disc(t, tau)[0], brute_disc(group.gaps, 3, t, tau))
        self.assertEqual(group.p(1000, 10), (0.0, 3))
        self.assertEqual(group.disc(1000, 10), (0.0, 3))
        self.assertEqual(Group().p(0, 1), (None, 0))


class SequenceModelTest(unittest.TestCase):
    def test_pace_buckets(self):
        self.assertEqual([pace_bucket(x) for x in (None, 0.5, 1.0, 2.9, 3.0, 29, 30, 500)],
                         [None, 0, 1, 1, 2, 3, 4, 4])

    def test_reply_without_tools_is_unlikely_to_return_soon(self):
        model = SequenceModel(agent_sessions(), k=30)
        # 80 replies at risk never return within 10 s, shrunk toward all requests:
        # 200 gaps and 40 session ends at risk, 160 of them back within 10 s.
        self.assertAlmostEqual(model.p(0, 10, NO_TOOL), 30 * (160 / 240) / 110)
        self.assertGreater(model.p(0, 10, "Read"), 0.9)
        self.assertLess(model.disc(0, 10, NO_TOOL), model.disc(0, 10, "Read"))
        no_tool = model.groups[("tool", NO_TOOL)]
        self.assertEqual((len(no_tool.gaps), no_tool.ends), (40, 40))

    def test_pace_follows_the_agent_loop_and_resets_after_a_human_turn(self):
        model = SequenceModel(agent_sessions())
        # Only the second Read and the Edit follow a completed agent gap.
        self.assertEqual(len(model.groups[("pace", 1)].gaps), 80)
        self.assertNotIn(("pace", 4), model.groups)

    def test_rare_tool_shrinks_toward_the_pooled_tool_level(self):
        seqs = dict(agent_sessions(), rare=[["Rare", 100.0]])
        model = SequenceModel(seqs, k=30)
        parent = model.groups["tools"].p(0, 10)[0]
        self.assertAlmostEqual(model.p(0, 10, "Rare"), (1 * 0.0 + 30 * parent) / 31)
        self.assertAlmostEqual(model.p(0, 10, "Unseen"), parent)

    def test_score_scales_value_per_mib_and_stays_above_untracked_blocks(self):
        model = SequenceModel(agent_sessions())
        p = model.p(0, 10, "Read")
        self.assertAlmostEqual(sequence_score(model, ("p", 10, 0), "Read", 0, None, 5.0, 2.0), p + EPS)
        self.assertAlmostEqual(sequence_score(model, ("p", 10, 1), "Read", 0, None, 5.0, 2.0), p * 2.5 + EPS)
        self.assertGreater(sequence_score(model, ("p", 10, 1), "Read", 0, None, -1.0, 2.0), 0)

    def test_sequences_keep_replies_ends_and_invalid_pairs(self):
        session = dict(week="w", session_id="1", requests=[
            dict(start_ms=0, end_ms=1000, tool_calls=[{"category": "Read"}]),
            dict(start_ms=1500, end_ms=None, tool_calls=[]),
            dict(start_ms=9000, end_ms=9500, tool_calls=[]),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps(session) + "\n" + json.dumps(session) + "\n")
            out = sequences([path])
        self.assertEqual(out, {"w:1": [["Read", 0.5], [NO_TOOL, "invalid"], [NO_TOOL, None]]})


if __name__ == "__main__":
    unittest.main()
