"""Global cache actions for an owned, isolated, sequential single-prefix demo.

Retain is a no-op, not a pin. Offload uses an already stored CPU copy, not a
new copy-on-command. Reset invalidates GPU prefix lookup, not CUDA allocation.
"""
import json
import math
import re
import time
import urllib.request

from statevalue.baselines.runner import metric_values

GPU_URL = "http://127.0.0.1:8000"
CPU_URL = "http://127.0.0.1:8080"
IDLE_METRICS = ("vllm:num_requests_running", "vllm:num_requests_waiting")


def json_request(url, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.loads(response.read())


def metrics_snapshot():
    with urllib.request.urlopen(GPU_URL + "/metrics", timeout=10) as response:
        raw = response.read().decode()
    values = metric_values(raw)
    for name in IDLE_METRICS:
        matches = re.findall(r"^" + re.escape(name) + r"(?:\{[^\n]*\})?\s+([^\s]+)$",
                             raw, re.MULTILINE)
        numbers = [float(value) for value in matches]
        values[name] = sum(numbers) if numbers and all(math.isfinite(n) and n >= 0 for n in numbers) else None
    return raw, values


def l1_state(status):
    """Fail closed on an unsupported status schema or configured extra tiers."""
    sm = status["storage_manager"]
    if status.get("is_healthy") is not True or sm["num_l2_adapters"] != 0:
        raise RuntimeError("Demo requires a healthy CPU-only LMCache with no L2 adapters")
    if status.get("chunk_size") != 16 or type(status.get("active_sessions")) is not int or status["active_sessions"] < 0:
        raise RuntimeError("Missing session state or unsupported CPU chunk size")
    l1 = sm["l1_manager"]
    for key in ("total_object_count", "write_locked_count", "read_locked_count",
                "temporary_count", "memory_used_bytes"):
        if type(l1.get(key)) is not int or l1[key] < 0:
            raise RuntimeError(f"Missing or invalid L1 status: {key}")
    return l1


class CacheActions:
    """Only construct inside a runner that owns all services and serializes work."""
    def __init__(self, services, emit, timeout=60):
        self.services, self.emit, self.timeout = services, emit, timeout

    def check_owned(self):
        names = {name for name, _ in self.services.processes}
        if names != {"vllm", "lmcache"} or any(p.poll() is not None for _, p in self.services.processes):
            raise RuntimeError("Actions require both live services owned by this runner")

    def wait_idle(self, minimum_objects=0):
        deadline = time.monotonic() + self.timeout
        stable = 0
        while time.monotonic() < deadline:
            self.check_owned()
            _, metrics = metrics_snapshot()
            status = json_request(CPU_URL + "/status")
            l1 = l1_state(status)
            idle = all(metrics.get(name) == 0 for name in IDLE_METRICS) and status["active_sessions"] == 0
            idle = idle and all(l1[key] == 0 for key in
                                ("write_locked_count", "read_locked_count", "temporary_count"))
            idle = idle and l1["total_object_count"] >= minimum_objects
            stable = stable + 1 if idle else 0
            if stable >= 3:
                return status
            time.sleep(.2)
        raise TimeoutError("Requests, CPU locks, or expected CPU objects did not settle")

    def reset_gpu(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            self.wait_idle()
            response = json_request(GPU_URL + "/reset_prefix_cache?reset_running_requests=false&reset_external=false", "POST")
            self.emit("gpu_reset_response", response=response)
            if response.get("success") is True:
                return response
            if response.get("success") is not False:
                raise RuntimeError("Unsupported GPU reset response")
            time.sleep(.2)
        raise TimeoutError("GPU reset refused: blocks still held")

    def clear_cpu(self):
        self.wait_idle()
        # The server force-clears even when force=false; idle/lock checks above
        # and exclusive owned services are therefore mandatory preconditions.
        response = json_request(CPU_URL + "/cache/clear", "POST", {"tier": "l1", "force": False})
        self.emit("cpu_clear_response", response=response)
        if response.get("status") != "ok" or response.get("cleared", {}).get("tier") != "l1":
            raise RuntimeError("CPU clear was not acknowledged")
        status = self.wait_idle()
        l1 = l1_state(status)
        if l1["total_object_count"] != 0 or l1["memory_used_bytes"] != 0:
            raise RuntimeError("CPU clear acknowledged but resident objects remain")
        return status

    def cold(self):
        self.reset_gpu()
        return self.clear_cpu()

    def apply(self, action, prefix_tokens):
        if action not in ("retain", "offload", "discard"):
            raise ValueError(f"Unknown action: {action}")
        if prefix_tokens <= 0 or prefix_tokens % 16:
            raise ValueError("Demo requires a positive, full-chunk prefix")
        before = self.wait_idle(minimum_objects=prefix_tokens // 16)
        self.emit("action_begin", action=action, before=before)
        if action in ("offload", "discard"):
            self.reset_gpu()
        after = self.clear_cpu() if action == "discard" else self.wait_idle(prefix_tokens // 16)
        self.emit("action_complete", action=action, after=after)
        return {"action": action, "scope": "global_isolated_single_prefix",
                "before": before, "after": after,
                "gpu_reset": action != "retain", "cpu_clear": action == "discard"}


def assess(action, measured, prefix_tokens, query_tokens):
    """Missing evidence fails acceptance; latency never substitutes for cache evidence."""
    gpu = measured.get("gpu_hit_tokens")
    cpu = measured.get("cpu_hit_tokens")
    computed = measured.get("prefill_tokens")
    restored = measured.get("retrieved_tokens")
    checks = {"fixed_output": measured.get("completion_tokens") == 32,
              "prompt_length": measured.get("prompt_tokens") == query_tokens,
              "no_preemption": measured.get("preemptions") == 0}
    if action == "retain":
        checks.update(gpu_reuse=gpu == prefix_tokens, no_cpu_restore=cpu == restored == 0,
                      suffix_only_prefill=computed == query_tokens - prefix_tokens)
    elif action == "offload":
        checks.update(no_gpu_reuse=gpu == 0, cpu_restore=cpu == restored == prefix_tokens,
                      suffix_only_prefill=computed == query_tokens - prefix_tokens)
    elif action == "discard":
        checks.update(no_gpu_reuse=gpu == 0, no_cpu_restore=cpu == restored == 0,
                      full_recompute=computed == query_tokens)
    else:
        raise ValueError(action)
    return {"passed": all(checks.values()), "checks": checks}
