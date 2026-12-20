"""Leakage, sparse support, pressure decisions and executor-scope boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from statevalue.policies.statevalue import (IdleState, RecoveryCosts, decide, execute_isolated,
                               fit, heldout_diagnostic, predict, training_rows)


def rows():
    return [dict(session_id=s, gap_s=g, tool_type=t, history_bucket="missing",
                 previous_template_gap_s=None)
            for s in ("a", "b", "c") for t, g in (("fast", 2), ("slow", 40))]


def costs():
    return RecoveryCosts(dict(passed=True, model=dict(name="test"), statistics=[
        dict(action=a, prefix_tokens=n, ttft=dict(median_ms=value * n / 512))
        for n in (512, 1024) for a, value in (("retain", 10), ("offload", 20), ("discard", 100))]))


def state(sid, **kw):
    values = dict(state_id=sid, prefix_tokens=512, gpu_bytes=2**20,
                  tool_type="fast", elapsed_s=0)
    values.update(kw)
    return IdleState(**values)


class StateValueTest(unittest.TestCase):
    def setUp(self):
        self.model = fit(rows(), min_gaps=1, min_sessions=1)

    def test_history_read_before_current_outcome_and_batches_not_individual_runtimes(self):
        tool = dict(name="terminal", category="test", arguments=[["command", "test <path>"]], subagent=None)
        requests = []
        for i, (start, end, tools) in enumerate([(0, 1000, [tool]), (3000, 4000, [tool]),
                                                (9000, 10000, [tool, tool]), (15000, 16000, [])]):
            requests.append(dict(step=i, turn_index=0, step_trigger="tool", start_ms=start,
                                 end_ms=end, model="m", provider="p", tool_calls=tools))
        session = dict(week="w", session_id="s", requests=requests)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps(session) + "\n")
            a, _ = training_rows([path])
            session["requests"][2]["start_ms"] = 9500
            path.write_text(json.dumps(session) + "\n")
            b, _ = training_rows([path])
        self.assertIsNone(a[0]["previous_template_gap_s"])
        self.assertEqual(a[1]["previous_template_gap_s"], 2)
        self.assertEqual(a[1]["previous_template_gap_s"], b[1]["previous_template_gap_s"])
        self.assertNotEqual(a[1]["gap_s"], b[1]["gap_s"])
        self.assertEqual(a[2]["tool_type"], "batch:test+test")
        self.assertIsNone(a[2]["previous_template_gap_s"])
        self.assertEqual(a[2]["gap_s"], 5)

    def test_sparse_history_falls_back_to_tool_then_pooled_then_constant(self):
        r = predict(self.model, "fast", 0, 50)
        self.assertEqual(r["source"], "tool")
        self.assertEqual(predict(self.model, "unseen", 0)["source"], "pooled")
        sparse = fit(rows(), min_gaps=100, min_sessions=10)
        self.assertEqual(predict(sparse, "fast", 0)["source"], "constant_fallback")
        self.assertGreater(predict(self.model, "fast", 10000)["probability"], 0)
        self.assertFalse(predict(self.model, "fast", 10000)["supported"])

    def test_out_of_order_transition_cannot_expose_future_history(self):
        tool = dict(name="terminal", category="test", arguments=[["command", "test"]], subagent=None)
        # The first gap is valid, but finishes after the later listed segment.
        requests = [dict(step=i, turn_index=0, step_trigger="tool", start_ms=start,
                         end_ms=end, model="m", provider="p", tool_calls=[tool])
                    for i, (start, end) in enumerate([(10000, 11000), (15000, 16000),
                                                      (1000, 2000), (3000, 4000)])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps(dict(week="w", session_id="s", requests=requests)) + "\n")
            extracted, _ = training_rows([path])
        self.assertEqual(len(extracted), 2)
        self.assertIsNone(extracted[1]["previous_template_gap_s"])

    def test_age_boundary_is_strict_and_rounding_is_visible(self):
        data = rows()
        for r in data:
            r["gap_s"] = 2
        model = fit(data, ages=[0, 1, 2], min_gaps=1, min_sessions=1)
        self.assertEqual(predict(model, "fast", 1.5)["landmark_s"], 1)
        self.assertEqual(predict(model, "fast", 2)["source"], "constant_fallback")
        last = predict(model, "fast", 1)
        for elapsed in (2, 500):
            clamped = predict(model, "fast", elapsed, tail="last")
            self.assertEqual((clamped["probability"], clamped["landmark_s"]), (last["probability"], 1))
        with self.assertRaises(ValueError):
            predict(model, "fast", 0, tail="other")
        with self.assertRaises(ValueError):
            predict(model, "fast", float("nan"))

    def test_supported_history_changes_the_lookup(self):
        data = [dict(session_id=s, gap_s=g, tool_type="test", history_bucket=b)
                for s in ("a", "b", "c") for b, g in (("le1", 2), ("gt60", 40))]
        model = fit(data, min_gaps=2, min_sessions=2)
        short = predict(model, "test", 0, 1)
        long = predict(model, "test", 0, 100)
        self.assertEqual(short["source"], "tool_history")
        self.assertGreater(short["probability"], long["probability"])
        self.assertEqual(predict(model, "test", 0)["source"], "tool")

    def test_invalid_residency_and_size_metadata_rejected(self):
        for kw in (dict(cpu_copy="false"), dict(gpu_bytes=0), dict(prefix_tokens=True),
                   dict(elapsed_s=float("nan")), dict(evictable=1)):
            with self.assertRaises(ValueError):
                state("one", **kw)

    def test_no_pressure_retains_everything(self):
        plan = decide(self.model, costs(), [state("one"), state("two", cpu_copy=True)], 0)
        self.assertEqual([r["action"] for r in plan["decisions"]], ["retain", "retain"])

    def test_score_uses_cpu_restore_when_copy_exists(self):
        plan = decide(self.model, costs(), [state("cpu", cpu_copy=True), state("none")], 2**20)
        selected = {r["state_id"]: r for r in plan["decisions"]}
        self.assertEqual(selected["cpu"]["action"], "offload")
        self.assertEqual(selected["none"]["action"], "retain")
        self.assertAlmostEqual(selected["cpu"]["expected_release_penalty_ms"],
                               selected["cpu"]["forecast"]["probability"] * 10)

    def test_discard_without_cpu_copy_and_overhead_can_change_choice(self):
        plan = decide(self.model, costs(), [state("one")], 1)
        self.assertEqual(plan["decisions"][0]["action"], "discard")
        expensive = decide(self.model, costs(), [state("one", cpu_copy=True)], 1, offload_control_ms=1000)
        self.assertEqual(expensive["decisions"][0]["action"], "discard")

    def test_protected_states_never_evicted_and_pressure_failure_has_no_partial_plan(self):
        with self.assertRaises(ValueError):
            decide(self.model, costs(), [state("active", evictable=False), state("idle")], 2 * 2**20)
        plan = decide(self.model, costs(), [state("active", evictable=False), state("idle")], 2**20)
        self.assertEqual(plan["decisions"][0]["action"], "retain")
        with self.assertRaises(ValueError):
            decide(self.model, costs(), [state("a"), state("a")], 0)

    def test_prefix_interpolation_and_profile_range(self):
        self.assertEqual(costs().at(768)["discard"], 150)
        for n in (0, 4096):
            with self.assertRaises(ValueError):
                costs().at(n)

    def test_heldout_own_label_does_not_change_own_forecast(self):
        original = rows()
        changed = deepcopy(original)
        changed[0]["gap_s"] = 100
        a = fit([r for r in original if r["session_id"] != "a"], min_gaps=1, min_sessions=1)
        b = fit([r for r in changed if r["session_id"] != "a"], min_gaps=1, min_sessions=1)
        self.assertEqual(predict(a, "fast", 0), predict(b, "fast", 0))
        self.assertEqual(heldout_diagnostic(original, min_gaps=1, min_sessions=1)["tested_sessions"], 3)

    def test_single_prefix_bridge_and_multi_state_rejection_before_mutation(self):
        controller = Mock()
        states = [state("one", cpu_copy=True)]
        plan = decide(self.model, costs(), states, 1)
        execute_isolated(plan, states, controller)
        controller.apply.assert_called_once_with("offload", 512)
        controller.reset_mock()
        with self.assertRaises(ValueError):
            execute_isolated(plan, states + [state("two")], controller)
        controller.apply.assert_not_called()


if __name__ == "__main__":
    unittest.main()
