"""Frozen workload invariants for the live multi-session comparison."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from statevalue.baselines.workload import digest
from statevalue.demos.live_interleaved import load_frozen_trace_workloads, make_workload, next_return_times, replay_pairs
from statevalue.profiling.live_interleaved import p95, summarize
from statevalue.workloads.live_trace import make_trace_workloads
from statevalue.workloads.trace import file_sha256


class InterleavedWorkloadTest(unittest.TestCase):
    def setUp(self):
        self.source = {'prompts': {'a':list(range(100,200))}}

    def test_paired_mixes_do_not_change_order_or_tools(self):
        for seed in (42,43,44):
            a,b=[make_workload(self.source,seed,m) for m in ('uniform','mixed')]
            self.assertEqual(a['events'],b['events'])
            self.assertEqual([c['tool_type'] for c in a['contexts'].values()],
                             [c['tool_type'] for c in b['contexts'].values()])
            self.assertEqual(digest(a),digest(make_workload(self.source,seed,'uniform')))

    def test_all_sessions_have_two_returns_after_cold_prime(self):
        for mix in ('uniform','mixed'):
            w=make_workload(self.source,42,mix)
            self.assertEqual(Counter(e['turn'] for e in w['events']),{0:16,1:16,2:16})
            self.assertEqual(Counter(e['context'] for e in w['events']),dict.fromkeys(w['contexts'],3))
            for key in w['contexts']:
                self.assertEqual([e['turn'] for e in w['events'] if e['context']==key],[0,1,2])
            self.assertEqual(len({tuple(c['tokens'][:16]) for c in w['contexts'].values()}),16)
            if mix=='mixed':
                self.assertEqual(Counter(len(c['tokens']) for c in w['contexts'].values()),{512:4,1024:4,2048:4,4096:4})
            # Shared prefix once; conservatively charge suffix plus output on every branch.
            self.assertLess(sum((len(c['tokens'])+3*48)*28672 for c in w['contexts'].values()),4*2**30)

    def test_seed_changes_order_and_tokens(self):
        a,b=[make_workload(self.source,s,'mixed') for s in (42,43)]
        self.assertNotEqual(a['events'],b['events'])
        self.assertNotEqual(a['contexts']['s00']['tokens'],b['contexts']['s00']['tokens'])

    def test_oracle_targets_the_next_ordered_request_in_the_same_session(self):
        events = [dict(context=key, order_time_s=time) for key, time in
                  (("a", 0.0), ("b", 2.0), ("a", 2.0), ("b", 2.0), ("a", 20.0))]
        self.assertEqual(next_return_times(events), [2.0, 2.0, 20.0, None, None])

    def test_noise_draw_is_fixed_by_request_identity(self):
        from statevalue.demos.live_interleaved import noise_draw
        draw = noise_draw(42, "s01", 7)
        self.assertEqual(draw, noise_draw(42, "s01", 7))
        self.assertTrue(0.0 <= draw < 1.0)
        draws = [noise_draw(42, f"s{i:02}", j) for i in range(20) for j in range(10)]
        self.assertTrue(0.3 < sum(d < 0.5 for d in draws) / len(draws) < 0.7)

    def test_reuse_frozen_cohort_checks_trace_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, heldout, calibration = (root / name for name in ("plan", "heldout", "calibration"))
            for path in (plan, heldout, calibration):
                path.write_text(path.name)
            cohorts = [dict(seed=42, contexts={"a": {}}), dict(seed=43, contexts={"b": {}})]
            config = dict(workload_sha256=digest(cohorts), trace_audit={"evaluated_sessions": 2},
                          inputs={str(p): file_sha256(p) for p in (plan, heldout, calibration)})
            (root / "config.json").write_text(json.dumps(config))
            (root / "workloads.json").write_text(json.dumps(cohorts))

            selected, audit = load_frozen_trace_workloads(root, plan, (heldout, calibration), [42])
            self.assertEqual(selected, cohorts[:1])
            self.assertEqual(audit["evaluated_sessions"], 1)
            heldout.write_text("changed")
            with self.assertRaisesRegex(ValueError, "trace input differs"):
                load_frozen_trace_workloads(root, plan, (heldout, calibration), [42])

    def test_counterbalanced_orders_keep_warmup_single(self):
        workloads = [dict(seed=42), dict(seed=43)]
        policies = ("lru", "statevalue")
        forward, reverse = policies, policies[::-1]
        measurement = list(replay_pairs(workloads, policies, "counterbalanced", "measurement"))
        self.assertEqual(measurement, [(workloads[0], 0, forward), (workloads[0], 1, reverse),
                                       (workloads[1], 0, reverse), (workloads[1], 1, forward)])
        self.assertEqual(list(replay_pairs(workloads[:1], policies, "counterbalanced", "warmup")),
                         [(workloads[0], 0, forward)])

    def test_heldout_trace_preserves_waits_and_reuses_only_shared_prefix(self):
        base = list(range(300))
        session_rows = [
            dict(week="week", session_id=str(i), requests=[
                dict(step=j, turn_index=0, start_ms=start, end_ms=start+1000,
                     step_trigger="tool" if j else "user", model="test", provider="test",
                     block_ids=base + [300+j], tool_calls=[{"category": tool}])
                for j, (start, tool) in enumerate(((0, "Read"), (1500, "Edit"), (4500, "Other")))])
            for i in range(17)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            trace, calibration = [Path(tmp) / name for name in ("test.jsonl", "train.jsonl")]
            trace.write_text("".join(json.dumps(row)+"\n" for row in session_rows))
            calibration.write_text(json.dumps(session_rows[0])+"\n")
            workloads, audit = make_trace_workloads(self.source, trace, calibration, [42], 512, 4096)
        self.assertEqual(audit["exclusions"]["calibration_overlap"], 1)
        w = workloads[0]
        self.assertNotIn(digest(("week", "0")), w["contexts"])
        self.assertEqual(len(w["contexts"]), 16)
        self.assertEqual(len(w["events"]), 48)
        for key, context in w["contexts"].items():
            self.assertEqual(len(context["tokens"]), 592)
            events = [e for e in w["events"] if e["context"] == key]
            self.assertEqual([e["tool_type_after"] for e in events], ["Read", "Edit", "Other"])
            for left, right, gap in zip(events, events[1:], (0.5, 2.0)):
                self.assertAlmostEqual(right["order_time_s"]-left["order_time_s"], gap)

    def test_whole_chain_replay_keeps_cohorts_and_cuts_at_a_prefix_break(self):
        base = list(range(300))
        starts = ((0, "Read"), (1500, "Edit"), (4500, "Other"), (6000, "Read"), (9000, "Read"))
        session_rows = [
            dict(week="week", session_id=str(i), requests=[
                dict(step=j, turn_index=0, start_ms=start, end_ms=start+1000,
                     step_trigger="tool" if j else "user", model="test", provider="test",
                     # Session 1 compacts its context at the fifth step.
                     block_ids=(list(range(1000, 1300)) if i == 1 and j == 4 else base + [300+j]),
                     tool_calls=[{"category": tool}])
                for j, (start, tool) in enumerate(starts)])
            for i in range(17)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            trace, calibration = [Path(tmp) / name for name in ("test.jsonl", "train.jsonl")]
            trace.write_text("".join(json.dumps(row)+"\n" for row in session_rows))
            calibration.write_text(json.dumps(session_rows[0])+"\n")
            three, audit3 = make_trace_workloads(self.source, trace, calibration, [42], 512, 4096)
            whole, audit = make_trace_workloads(self.source, trace, calibration, [42], 512, 4096,
                                                steps_per_session=None)
            with self.assertRaises(ValueError):
                make_trace_workloads(self.source, trace, calibration, [42], 512, 4096, steps_per_session=2)
        self.assertNotIn("steps_per_session", audit3)
        self.assertEqual(audit["exclusions"]["chains_cut_at_prefix_break"], 1)
        self.assertEqual(audit["replayed_requests"], 15 * 5 + 4)
        a, b = three[0], whole[0]
        self.assertEqual({k: c["tokens"] for k, c in a["contexts"].items()},
                         {k: c["tokens"] for k, c in b["contexts"].items()})
        self.assertEqual([e for e in b["events"] if e["turn"] < 3], a["events"])
        cut = digest(("week", "1"))
        for key in b["contexts"]:
            events = [e for e in b["events"] if e["context"] == key]
            self.assertEqual(len(events), 4 if key == cut else 5)
            for left, right, gap in zip(events, events[1:], (0.5, 2.0, 0.5, 2.0)):
                self.assertAlmostEqual(right["order_time_s"]-left["order_time_s"], gap)

    def test_three_arm_orders_balance_positions(self):
        policies = ("lru", "statevalue", "statevalue_fixed_probability")
        workloads = [dict(seed=seed) for seed in (42, 43, 44)]
        pairs = list(replay_pairs(workloads, policies, "counterbalanced", "measurement"))
        self.assertEqual(len(pairs), 6)
        for index in range(0, len(pairs), 2):
            self.assertEqual(pairs[index][2], pairs[index+1][2][::-1])
        for position in range(len(policies)):
            self.assertEqual(Counter(arms[position] for _, _, arms in pairs), dict.fromkeys(policies, 2))

    def test_tail_metric_nearest_rank(self):
        self.assertEqual(p95(list(range(1,21))),19)

    def test_prefix_misses_count_recompute_without_cpu_tier(self):
        def row(role, gpu, computed, prefix=4096):
            return dict(role=role, prefix_tokens=prefix, prompt_tokens=prefix + 16, gpu_hit_tokens=gpu,
                        computed_prefill_tokens=computed, cpu_restore_tokens=0, cpu_store_tokens=0,
                        cpu_drain_ms=1.0, cpu_store_server_ms=0.0, cpu_restore_server_ms=0.0,
                        cpu_resident_bytes=0, storage_inclusive_latency_ms=50.0, ttft_ms=40.0, latency_ms=50.0,
                        decision_ms=0.1, hook_ms=0.1, evicted_cached_blocks=0, cached_gpu_bytes=0,
                        torch_peak_allocated_bytes=0, torch_peak_reserved_bytes=0)
        rows = [row('prime', 0, 4112), row('return', 4096, 16), row('return', 2048, 2064), row('return', 0, 4112)]
        summary = summarize(rows)
        self.assertEqual(summary['returning_requests_with_prefix_miss'], 2)
        self.assertEqual(summary['returning_requests_with_cpu_restore'], 0)
        self.assertEqual(summary['recomputed_prefix_tokens'], 2048 + 4096)

if __name__=='__main__':
    unittest.main()
