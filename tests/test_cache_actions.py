"""Action evidence and global invalidation preconditions; no GPU required."""
import unittest
from unittest.mock import Mock, patch

from statevalue.demos.actions import probe_inputs, trial_schedule
from statevalue.cache.actions import CacheActions, assess, l1_state


def status(objects=256, **fields):
    l1 = dict(total_object_count=objects, write_locked_count=0, read_locked_count=0,
              temporary_count=0, memory_used_bytes=objects * 16)
    l1.update(fields)
    return dict(is_healthy=True, active_sessions=0, chunk_size=16,
                storage_manager=dict(num_l2_adapters=0, l1_manager=l1))


class EvidenceTest(unittest.TestCase):
    def test_profile_schedule_excludes_warmup_and_rotates_orders(self):
        from collections import Counter
        lengths = [512, 1024, 2048, 4096]
        actions = ["retain", "offload", "discard"]
        schedule = trial_schedule(actions, 10, lengths, 2)
        counts = Counter((s["stage"], s["prefix_tokens"], s["action"]) for s in schedule)
        self.assertEqual(len(schedule), 144)
        self.assertTrue(all(counts[("warmup", n, a)] == 2 for n in lengths for a in actions))
        self.assertTrue(all(counts[("measurement", n, a)] == 10 for n in lengths for a in actions))
        self.assertTrue(all(s["stage"] == "warmup" for s in schedule[:24]))
        measured = schedule[24:]
        for length in lengths:
            orders = []
            for repeat in range(1, 11):
                orders.append(tuple(s["action"] for s in measured if s["repeat"] == repeat and s["prefix_tokens"] == length))
            self.assertEqual(len(set(orders)), 3)

    def test_three_paths_require_distinct_evidence(self):
        for action, gpu, cpu, computed in (("retain", 4096, 0, 16),
                                          ("offload", 0, 4096, 16),
                                          ("discard", 0, 0, 4112)):
            measured = dict(gpu_hit_tokens=gpu, cpu_hit_tokens=cpu, prefill_tokens=computed,
                            retrieved_tokens=cpu, completion_tokens=32, prompt_tokens=4112, preemptions=0)
            self.assertTrue(assess(action, measured, 4096, 4112)["passed"])
            for key in measured:
                missing = dict(measured, **{key: None})
                self.assertFalse(assess(action, missing, 4096, 4112)["passed"], (action, key))
            wrong = dict(measured, prefill_tokens=computed + 1)
            self.assertFalse(assess(action, wrong, 4096, 4112)["passed"])

    def test_cannot_call_recompute_an_offload(self):
        measured = dict(gpu_hit_tokens=0, cpu_hit_tokens=0, retrieved_tokens=0,
                        prefill_tokens=4112, completion_tokens=32, prompt_tokens=4112, preemptions=0)
        self.assertFalse(assess("offload", measured, 4096, 4112)["passed"])

    def test_probe_requires_identical_full_prefix_and_suffix(self):
        plan = dict(kind="pressure_probe", sessions=[dict(steps=[
            dict(label="A_first", prompt_ref="a"), dict(label="A_repeat", prompt_ref="b")])],
            prompts=dict(a=[1] * 32, b=[1] * 32 + [2] * 16))
        self.assertEqual(len(probe_inputs(plan)[1]), 48)
        plan["prompts"]["b"][0] = 3
        with self.assertRaises(ValueError):
            probe_inputs(plan)


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.control = CacheActions(Mock(), Mock(), timeout=.01)

    def test_no_attach_to_unowned_or_dead_service(self):
        self.control.services.processes = []
        with self.assertRaises(RuntimeError):
            self.control.check_owned()
        self.control.services.processes = [("vllm", Mock(poll=Mock(return_value=0))),
                                          ("lmcache", Mock(poll=Mock(return_value=None)))]
        with self.assertRaises(RuntimeError):
            self.control.check_owned()

    def test_fail_closed_on_missing_status_or_extra_tiers(self):
        for invalid in (status(write_locked_count=None), status(read_locked_count=-1)):
            with self.assertRaises(RuntimeError):
                l1_state(invalid)
        invalid = status()
        invalid["storage_manager"]["num_l2_adapters"] = 1
        with self.assertRaises(RuntimeError):
            l1_state(invalid)

    def test_each_action_has_only_intended_mutations(self):
        for action, reset, clear in (("retain", False, False), ("offload", True, False), ("discard", True, True)):
            with patch.object(self.control, "wait_idle", return_value=status()), \
                    patch.object(self.control, "reset_gpu") as gpu, \
                    patch.object(self.control, "clear_cpu", return_value=status(0)) as cpu:
                self.control.apply(action, 4096)
                self.assertEqual(gpu.called, reset)
                self.assertEqual(cpu.called, clear)

    def test_cpu_clear_cannot_run_when_idle_check_fails(self):
        with patch.object(self.control, "wait_idle", side_effect=TimeoutError), \
                patch("statevalue.cache.actions.json_request") as request:
            with self.assertRaises(TimeoutError):
                self.control.clear_cpu()
            request.assert_not_called()

    def test_discard_cannot_clear_cpu_when_gpu_reset_fails(self):
        with patch.object(self.control, "wait_idle", return_value=status()), \
                patch.object(self.control, "reset_gpu", side_effect=TimeoutError), \
                patch.object(self.control, "clear_cpu") as clear:
            with self.assertRaises(TimeoutError):
                self.control.apply("discard", 4096)
            clear.assert_not_called()

    def test_cpu_clear_requires_empty_cache_after_ack(self):
        with patch.object(self.control, "wait_idle", return_value=status()), \
                patch("statevalue.cache.actions.json_request", return_value={"status": "ok", "cleared": {"tier": "l1"}}):
            with self.assertRaises(RuntimeError):
                self.control.clear_cpu()

    def test_gpu_reset_requires_true_success_not_http_200(self):
        with patch.object(self.control, "wait_idle", return_value=status()), \
                patch("statevalue.cache.actions.json_request", return_value={"message": "ok"}):
            with self.assertRaises(RuntimeError):
                self.control.reset_gpu()

    def test_locked_cpu_or_unknown_gpu_activity_never_counts_as_idle(self):
        active = status()
        active["active_sessions"] = 1
        for metric, cpu in ((0, status(write_locked_count=1)), (None, status()), (0, active)):
            with patch.object(self.control, "check_owned"), \
                    patch("statevalue.cache.actions.metrics_snapshot", return_value=("", {
                        "vllm:num_requests_running": metric, "vllm:num_requests_waiting": 0})), \
                    patch("statevalue.cache.actions.json_request", return_value=cpu), \
                    patch("statevalue.cache.actions.time.sleep"):
                with self.assertRaises(TimeoutError):
                    self.control.wait_idle()


if __name__ == "__main__":
    unittest.main()
