"""Frozen workload invariants for the live multi-session comparison."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from statevalue.baselines.workload import digest
from statevalue.demos.live_interleaved import make_workload, replay_pairs
from statevalue.profiling.live_interleaved import p95
from statevalue.workloads.live_trace import make_trace_workloads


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

if __name__=='__main__':
    unittest.main()
