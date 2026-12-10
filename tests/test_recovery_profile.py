"""Profiling aggregation must retain slow paths and reject incomplete evidence."""
import json
from pathlib import Path
import tempfile
import unittest

from statevalue.profiling.recovery import describe, summarize
from statevalue.workloads.trace import file_sha256


class ProfileReportTest(unittest.TestCase):
    def fixture(self, root):
        (root / "services").mkdir()
        (root / "services/vllm-test.log").write_text("GPU KV cache size: 9,360 tokens\n")
        (root / "profile-inputs.json").write_text("{}")
        config = dict(kind="recovery_cost_profile", actions=["retain", "offload", "discard"],
                      prefix_lengths=[32], warmup_repeats=1, repeats=1,
                      profile_inputs_sha256=file_sha256(root / "profile-inputs.json"),
                      model=dict(kv_bytes_per_token=28672), versions={}, gpu_kv_bytes=268435456,
                      timing_definition="test", timing_excludes=[], scope="test", started="test", source_sha256={})
        rows = []
        for stage in ("warmup", "measurement"):
            for action, gpu, cpu, prefill, ttft in (("retain", 32, 0, 16, .010),
                    ("offload", 0, 32, 16, .020), ("discard", 0, 0, 48, .015)):
                rows.append(dict(stage=stage, prefix_tokens=32, action=action, repeat=1,
                    acceptance=dict(passed=True), measured=dict(gpu_hit_tokens=gpu, cpu_hit_tokens=cpu,
                    retrieved_tokens=cpu, prefill_tokens=prefill, preemptions=0, prompt_tokens=48, completion_tokens=32),
                    ttft_s=ttft, latency_s=.1,
                    receipt=dict(before=dict(storage_manager=dict(l1_manager=dict(memory_configured_bytes=4*1024**3))))))
        (root / "config.json").write_text(json.dumps(config))
        (root / "summary.json").write_text(json.dumps(dict(passed=True, trials=rows, finished="test", measurement_jit_warnings=[])))
        (root / "events.jsonl").write_text('\n'.join(json.dumps(dict(event="request_complete")) for _ in range(12)))

    def test_descriptive_spread_keeps_all_observations(self):
        result = describe([1, 2, 3, 100])
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["median_ms"], 2.5)
        self.assertEqual(result["max_ms"], 100)
        self.assertEqual(result["q3_ms"], 27.25)
        for invalid in ([], [0], [float('nan')], [float('inf')]):
            with self.assertRaises(ValueError):
                describe(invalid)

    def test_warmups_excluded_and_negative_cpu_savings_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            result, measured = summarize(root)
            self.assertEqual(result["measured_samples"], 3)
            self.assertEqual(result["excluded_warmup_samples"], 3)
            self.assertEqual(result["successful_requests"], 12)
            self.assertEqual(result["paired_effects"][0]["cpu_restore_saved_ms"]["median"], -5)
            self.assertEqual(result["paired_effects"][0]["gpu_over_cpu_saved_ms"]["median"], 10)
            self.assertTrue(all(r["stage"] == "measurement" for r in measured))

    def test_rejects_incomplete_condition_counts_or_false_path(self):
        for incomplete in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); self.fixture(root)
                p = root / "summary.json"; s = json.loads(p.read_text())
                if incomplete:
                    s["trials"].pop()
                else:
                    s["trials"][-1]["measured"]["prefill_tokens"] = 16
                p.write_text(json.dumps(s))
                with self.assertRaises(ValueError):
                    summarize(root)


if __name__ == "__main__":
    unittest.main()
