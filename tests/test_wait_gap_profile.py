"""Boundary conditions, clustered uncertainty, held-out isolation and audit counts."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from statevalue.profiling.wait_gaps import extract, conditional, bootstrap_intervals, heldout_check, distribution


def source_session(sid="one",batch=False,terminal=False):
    tools=[dict(category="Read",latency_ms=2000,subagent=None)]
    if batch:tools.append(dict(category="Read",latency_ms=2000,subagent=None))
    return dict(week="w",session_id=sid,end_ms=3500,requests=[
        dict(step=0,turn_index=0,start_ms=0,end_ms=1000,step_trigger="user",model="m",provider="p",tool_calls=tools),
        dict(step=1,turn_index=0,start_ms=3000,end_ms=3500,step_trigger="tool",model="m",provider="p",
             tool_calls=[dict(category="Read",subagent=None)] if terminal else [])])


class WaitGapTest(unittest.TestCase):
    def test_batch_is_one_gap_and_terminal_unknown_is_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl'
            path.write_text(json.dumps(source_session(batch=True,terminal=True))+'\n')
            rows,sessions,audit,excluded=extract([path])
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['gap_s'],2)
            self.assertEqual(rows[0]['tool_count'],2)
            self.assertTrue(rows[0]['reported_latency_matches_gap'])
            self.assertEqual(audit['terminal_tool_without_next_request'],1)
            self.assertEqual(sessions[0]['recorded_terminal_followup_s'],0)

    def test_rejected_transition_is_not_bridged_or_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl'; session=source_session()
            session['requests'][1]['step_trigger']='user'
            path.write_text(json.dumps(session)+'\n')
            rows,_,_,excluded=extract([path])
            self.assertEqual(rows,[]);self.assertEqual(excluded['not_serial_tool_chain'],1)

    def test_duplicate_session_is_not_double_weighted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl';line=json.dumps(source_session())
            path.write_text(line+'\n'+line+'\n')
            rows,_,_,excluded=extract([path])
            self.assertEqual(len(rows),1);self.assertEqual(excluded['duplicate_source_session'],1)

    def test_conditional_boundary_and_empty_risk_set(self):
        rows=[dict(session_id='a',gap_s=x) for x in [1,2,3]]
        points=conditional(rows,[1,3],[1],min_risk=1,min_sessions=1)
        self.assertEqual(points[0]['risk_gaps'],2)
        self.assertEqual(points[0]['returned_within_horizon'],1)
        self.assertEqual(points[0]['estimate'],.5)
        self.assertEqual(points[1]['risk_gaps'],0)
        self.assertIsNone(points[1]['estimate']);self.assertFalse(points[1]['supported'])

    def test_sparse_sessions_stay_marked_even_with_many_gaps(self):
        rows=[dict(session_id='a',gap_s=2)]*100
        point=conditional(rows,[0],[10],min_risk=30,min_sessions=10)[0]
        self.assertEqual(point['estimate'],1)
        self.assertFalse(point['supported'])

    def test_session_bootstrap_is_reproducible_and_preserves_clusters(self):
        rows=[dict(session_id='a',gap_s=1)]*4+[dict(session_id='b',gap_s=4)]*2
        a=conditional(rows,[0,10],[2],min_risk=1,min_sessions=1);b=deepcopy(a)
        bootstrap_intervals(rows,a,draws=100,seed=42)
        bootstrap_intervals(rows,b,draws=100,seed=42)
        self.assertEqual(a,b)
        self.assertEqual(a[0]['cluster_bootstrap_low'],0)
        self.assertEqual(a[0]['cluster_bootstrap_high'],1)
        self.assertIsNone(a[1]['cluster_bootstrap_low'])

    def test_heldout_gap_cannot_change_its_training_predictions(self):
        rows=[dict(session_id=s,gap_index=i,gap_s=g) for s,gs in
              [('a',[1,2]),('b',[2,4]),('held',[8])] for i,g in enumerate(gs)]
        _,p=heldout_check(rows,[10],ages=[0],min_risk=1,min_sessions=1)
        changed=deepcopy(rows);changed[-1]['gap_s']=100
        _,q=heldout_check(changed,[10],ages=[0],min_risk=1,min_sessions=1)
        a=next(r for r in p if r['session_id']=='held');b=next(r for r in q if r['session_id']=='held')
        for name in ('constant_frequency','mean_exponential','elapsed_conditional'):
            self.assertEqual(a[name],b[name])
        self.assertNotEqual(a['label'],b['label'])

    def test_long_tail_is_not_trimmed(self):
        d=distribution([1,2,1000])
        self.assertEqual(d['max_s'],1000);self.assertEqual(d['median_s'],2)
        self.assertEqual(d['n'],3)


if __name__=='__main__':unittest.main()
