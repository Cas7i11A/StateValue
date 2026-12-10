"""Hand-counted recoveries, causal decisions, active/CPU constraints, cold controls."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from statevalue.policies.baselines import fit_mean_waits
from statevalue.policies.statevalue import RecoveryCosts, fit
from statevalue.simulation.engine import Simulator
from statevalue.simulation.report import aggregate, paired
from statevalue.simulation.workload import Request, capacity_bounds, event_stream, prepare


def costs():
    return RecoveryCosts(dict(passed=True, model=dict(kv_bytes_per_token=1), statistics=[
        dict(action=a, prefix_tokens=512, ttft=dict(median_ms=value))
        for a, value in (("retain", 10), ("offload", 20), ("discard", 100))]))


def model():
    return fit([dict(session_id=s, gap_s=g, tool_type=t, history_bucket="missing")
                for s in ("a", "b", "c") for t, g in (("fast", 1), ("slow", 100))],
               min_gaps=1, min_sessions=1)


def request(context, index, start, end, tool="fast"):
    return Request(context, context, index, start, end, 512, tool)


def hand_workload(last="B"):
    return [request("A", 0, 0, 1, "slow"), request("B", 0, 2, 3),
            request("A", 1, 4, 5, "slow"), request("C", 0, 6, 7),
            request(last, 1 if last == "B" else 2, 8, 9)]


class SimulationTest(unittest.TestCase):
    def test_hand_counted_lru_no_cpu(self):
        simulator = Simulator(costs(), model(), "lru", 1024, audit=True)
        result = simulator.run(hand_workload())
        self.assertEqual(result["recovery_ms"], 410)
        self.assertEqual(result["mean_returning_recovery_ms"], 55)
        self.assertEqual([r["context_id"] for r in simulator.actions], ["B", "A"])
        self.assertEqual(result["returning_path_counts"], {"retain": 1, "discard": 1})

    def test_three_actions_fresh_offload_with_charged_write(self):
        simulator = Simulator(costs(), model(), "lru", 1024, 512,
                              mode="on_eviction", write_ms_per_mib=2048, audit=True)
        result = simulator.run(hand_workload())
        self.assertEqual(result["recovery_ms"], 330)
        self.assertEqual(result["assumed_write_ms"], 2)
        self.assertEqual(result["modeled_total_ms"], 332)
        self.assertEqual(result["counts"]["offload"], 2)
        self.assertEqual(result["counts"]["cpu_evictions"], 1)
        self.assertEqual(result["returning_path_counts"], {"retain": 1, "offload": 1})

    def test_fixed_ttl_expires_at_boundary_before_lookup_without_pressure(self):
        requests = [request("A", 0, 0, 1), request("A", 1, 4, 5)]
        for cpu, path in ((0, "discard"), (512, "offload")):
            simulator = Simulator(costs(), model(), "fixed_ttl", 1024, cpu, audit=True, ttl_s=3)
            result = simulator.run(requests)
            self.assertEqual(result["returning_path_counts"], {path: 1})
            self.assertEqual(result["counts"]["ttl_expirations"], 1)
            self.assertEqual(simulator.actions[0]["reason"], "ttl")

    def test_mean_duration_keeps_fast_context_with_same_recovery_cost(self):
        means = fit_mean_waits([dict(session_id="s", tool_type=t, gap_s=g)
                                for t, g in (("fast", 1), ("slow", 20))],
                               min_gaps=1, min_sessions=1)
        simulator = Simulator(costs(), model(), "mean_duration", 1024, audit=True, mean_waits=means)
        result = simulator.run(hand_workload())
        self.assertEqual([a["context_id"] for a in simulator.actions], ["A"])
        self.assertEqual(result["returning_path_counts"], {"retain": 2})
        self.assertIsNone(simulator.actions[0]["probability"])

    def test_value_policy_can_win_and_lose(self):
        for last, expected_lru, expected_value in (("B", 410, 320), ("A", 320, 410)):
            lru = Simulator(costs(), model(), "lru", 1024).run(hand_workload(last))
            value = Simulator(costs(), model(), "statevalue", 1024).run(hand_workload(last))
            self.assertEqual(lru["recovery_ms"], expected_lru)
            self.assertEqual(value["recovery_ms"], expected_value)

    def test_expensive_fresh_write_selects_discard(self):
        simulator = Simulator(costs(), model(), "statevalue", 1024, 512,
                              mode="on_eviction", write_ms_per_mib=10**9, audit=True)
        result = simulator.run(hand_workload())
        self.assertEqual(result["counts"].get("offload", 0), 0)
        self.assertEqual(result["counts"].get("cpu_writes", 0), 0)
        self.assertTrue(all(r["action"] == "discard" for r in simulator.actions))

    def test_active_prefixes_protected_and_infeasibility_not_silenced(self):
        requests = [request("A", 0, 0, 10), request("B", 0, 1, 2), request("C", 0, 3, 4)]
        simulator = Simulator(costs(), model(), "lru", 1024, audit=True)
        simulator.run(requests)
        self.assertEqual([r["context_id"] for r in simulator.actions], ["B"])
        self.assertEqual(capacity_bounds(requests, 1)["peak_active_bytes"], 1024)
        with self.assertRaisesRegex(ValueError, "active capacity"):
            Simulator(costs(), model(), "lru", 512).run(requests)

    def test_cpu_capacity_and_lru_eviction_on_write_through(self):
        simulator = Simulator(costs(), model(), "lru", 1536, 512)
        result = simulator.run(hand_workload())
        self.assertEqual(result["peak_cpu_bytes"], 512)
        self.assertEqual(result["counts"]["gpu_evictions"] if "gpu_evictions" in result["counts"] else 0, 0)
        self.assertGreater(result["counts"]["cpu_evictions"], 0)
        self.assertEqual(sum(s.size for s in simulator.states.values() if s.cpu), simulator.cpu_used)

    def test_no_gpu_eviction_control_and_cold_initialization(self):
        requests = hand_workload()
        values = []
        for policy in ("lru", "statevalue"):
            simulator = Simulator(costs(), model(), policy, 1536)
            result = simulator.run(requests)
            self.assertEqual(result["counts"].get("gpu_evictions", 0), 0)
            self.assertEqual(result["compulsory_requests"], 3)
            self.assertEqual(result["returning_path_counts"], {"retain": 2})
            self.assertEqual(result["recovery_ms"], 320)
            values.append(result["returning_recovery_ms"])
            with self.assertRaises(ValueError):
                simulator.run(requests)
        self.assertEqual(values[0], values[1])

    def test_future_request_cannot_change_earlier_decision(self):
        a = Simulator(costs(), model(), "statevalue", 1024, audit=True)
        b = Simulator(costs(), model(), "statevalue", 1024, audit=True)
        a.run(hand_workload("A")); b.run(hand_workload("B"))
        self.assertEqual(a.actions[0], b.actions[0])

    def test_lru_decisions_do_not_use_predictor(self):
        with patch("statevalue.simulation.engine.predict", side_effect=AssertionError("LRU looked at predictor")):
            Simulator(costs(), None, "lru", 1024).run(hand_workload())

    def test_shared_cpu_admission_primary_has_identical_no_eviction_behavior(self):
        outcomes = []
        for policy in ("lru", "statevalue"):
            result = Simulator(costs(), model(), policy, 1536, 512).run(hand_workload())
            outcomes.append((result["counts"], result["modeled_total_ms"]))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_invalid_intervals_and_negative_cost_rejected(self):
        for intervals in ([request("a", 0, 0, 0)],
                          [request("a", 0, 0, 3), request("a", 1, 2, 4)]):
            with self.assertRaises(ValueError):
                event_stream(intervals)
        with self.assertRaises(ValueError):
            Simulator(costs(), model(), "lru", 1024, write_ms_per_mib=-1)
        with self.assertRaises(ValueError):
            Simulator(costs(), model(), "lru", 1024, write_ms_per_mib=1)

    def test_fold_generation_preserves_gaps_and_past_history(self):
        tool = dict(name="terminal", category="fast", arguments=[["command", "test"]], subagent=None)
        sessions = []
        for sid in ("a", "b", "c", "d"):
            requests = [dict(step=i, turn_index=0, step_trigger="tool", start_ms=start, end_ms=end,
                             model="m", provider="p", tool_calls=[tool])
                        for i, (start, end) in enumerate(((1000, 2000), (4000, 5000), (8000, 9000)))]
            sessions.append(dict(session_id=sid, week="w", requests=requests))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.jsonl"
            source.write_text("\n".join(json.dumps(s) for s in sessions))
            plan = prepare([source], folds=2, lengths=(512,), layout_seeds=(42,))
            other = prepare([source], folds=2, lengths=(512,), layout_seeds=(42,))
        self.assertEqual(plan, other)
        self.assertEqual(set(plan["assignment"].values()), {0, 1})
        for sid in plan["assignment"]:
            records = [r for r in plan["layouts"]["42"] if r["session_id"] == sid]
            self.assertAlmostEqual(records[1]["start_s"] - records[0]["end_s"], 2)
            self.assertAlmostEqual(records[2]["start_s"] - records[1]["end_s"], 3)
            self.assertIsNone(records[0]["previous_template_gap_s"])
            self.assertEqual(records[1]["previous_template_gap_s"], 2)

    def test_aggregation_denominators_and_negative_comparison_retained(self):
        runs = []
        for policy in ("lru", "statevalue"):
            row = Simulator(costs(), model(), policy, 1024).run(hand_workload("A"))
            row.update(fold=0, layout_seed=42)
            runs.append(row)
        summary = aggregate(runs)
        result = paired(summary)[0]
        self.assertEqual(result["saving_ms"], -45)
        self.assertEqual(result["metric"], "mean_returning_recovery_ms")
        self.assertEqual(summary[0]["returning_requests"], 2)

    def test_cli_freezes_disjoint_folds_and_preserves_existing_output(self):
        root = Path(__file__).resolve().parents[1]
        tool = dict(name="terminal", category="fast", subagent=None)
        sessions = [dict(session_id=sid, week="w", requests=[
            dict(step=i, turn_index=0, step_trigger="tool", start_ms=start,
                 end_ms=start + 500, model="m", provider="p", tool_calls=[tool])
            for i, start in enumerate((1000, 3000, 5000))]) for sid in ("a", "b", "c", "d")]
        profile = dict(passed=True, model=dict(kv_bytes_per_token=1), statistics=[
            dict(action=a, prefix_tokens=512, ttft=dict(median_ms=n))
            for a, n in (("retain", 10), ("offload", 20), ("discard", 100))])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source, cost = tmp / "source.jsonl", tmp / "costs.json"
            source.write_text("\n".join(json.dumps(s) for s in sessions))
            cost.write_text(json.dumps(profile))
            command = [sys.executable, str(root / "scripts/compare_policies.py"), str(source),
                       "--costs", str(cost), "--output", str(tmp / "raw"), "--report", str(tmp / "report"),
                       "--folds", "2", "--layout-seeds", "42", "--cpu-mib", "0", "1",
                       "--write-rates", "0", "1", "--no-plots"]
            result = subprocess.run(command, cwd=tmp, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            config = json.loads((tmp / "raw/config.json").read_text())
            for split in config["source_splits"]:
                self.assertFalse(set(split["training_sessions"]) & set(split["test_sessions"]))
                self.assertEqual(len(split["test_sessions"]), 2)
            data = json.loads((tmp / "report/results.json").read_text())
            self.assertTrue(all(r["returning_requests"] == 8 for r in data["aggregates"]))
            before = (tmp / "report/results.json").read_bytes()
            again = subprocess.run(command, cwd=tmp, capture_output=True, text=True, timeout=20)
            self.assertEqual(again.returncode, 2)
            self.assertEqual(before, (tmp / "report/results.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
