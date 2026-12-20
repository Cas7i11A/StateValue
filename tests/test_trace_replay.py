"""CPU-only checks for converting FreeInference sessions into replay plans."""
import json
import gzip
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from statevalue.workloads.trace import convert_session, extract_segments, open_trace


def raw_session(cid="a", start=1000):
    return dict(session_id=cid, week="week-1", requests=[
        dict(step=0, turn_index=0, start_ms=start, end_ms=start + 100,
             model="m", provider="p", tool_calls=[dict(category="shell", subagent=None)]),
        dict(step=1, turn_index=0, step_trigger="tool", start_ms=start + 150,
             end_ms=start + 200, model="m", provider="p", tool_calls=[])])


class ConversionTest(unittest.TestCase):
    def test_extracts_turns_and_preserves_batch_wait(self):
        first = raw_session()
        second = raw_session(start=2000)
        for request in second["requests"]:
            request["step"] += 2
            request["turn_index"] = 1
        second["requests"][0]["step_trigger"] = "user"
        first["requests"][0]["tool_calls"].append(dict(category="read", subagent=None))
        first["requests"] += second["requests"]
        excluded = Counter()
        segments = extract_segments(first, excluded)
        self.assertEqual(len(segments), 2)
        self.assertEqual(excluded, {"not_serial_tool_chain": 1})
        self.assertEqual([s["source_start_ms"] for s in segments], [1000, 2000])
        self.assertEqual([step["source_step"] for step in segments[1]["steps"]], [2, 3])
        self.assertEqual(segments[0]["steps"][0]["tool_count"], 2)
        self.assertEqual(segments[0]["steps"][0]["gap_after_s"], .05)
        self.assertEqual(segments[0]["steps"][-1]["gap_after_s"], None)

    def test_invalid_transition_is_not_bridged(self):
        first = raw_session()
        second = raw_session(start=2000)
        for request in second["requests"]:
            request["step"] += 2
        second["requests"][0]["step_trigger"] = "tool"
        first["requests"][1]["tool_calls"] = [dict(category="shell", subagent={})]
        first["requests"] += second["requests"]
        excluded = Counter()
        segments = extract_segments(first, excluded)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["steps"][0]["source_step"], 2)
        self.assertEqual(excluded["subagent"], 2)

    def test_gzip_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl.gz"
            with gzip.open(path, "wt") as stream:
                stream.write(json.dumps(raw_session()) + "\n")
            with open_trace(path) as stream:
                self.assertEqual(convert_session(json.loads(next(stream)))["session_id"], "week-1:a")

    def test_gap_and_exclusions(self):
        self.assertEqual(convert_session(raw_session())["steps"][0]["gap_after_s"], .05)
        for mutate, reason in [
            (lambda s: s["requests"][1].update(start_ms=1050), "overlapping_requests"),
            (lambda s: s["requests"][0]["tool_calls"][0].update(subagent={}), "subagent"),
            (lambda s: s["requests"][0]["tool_calls"].append({}), "parallel_tools"),
            (lambda s: s["requests"][1].update(step_trigger="user"), "not_serial_tool_chain"),
        ]:
            session = raw_session()
            mutate(session)
            with self.assertRaisesRegex(ValueError, reason):
                convert_session(session)


if __name__ == "__main__":
    unittest.main()
