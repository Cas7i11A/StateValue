"""Owned LMCache CPU tier, with completed-transfer evidence for live pilots."""
import os
import re
import time

from statevalue.baselines.runner import Services, port_busy
from statevalue.cache.actions import CPU_URL, json_request, l1_state


def transfer_stats(text):
    result = {}
    for verb, prefix in (("Stored", "store"), ("Retrieved", "restore")):
        matches = re.findall(r"\b" + verb + r"\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+seconds", text)
        result[prefix + "_tokens"] = sum(int(n) for n, _ in matches)
        result[prefix + "_server_ms"] = sum(float(seconds) * 1000 for _, seconds in matches)
    return result


def split_cached_tokens(cached, transfer):
    stats = (transfer or {}).get("cached_token_stats")
    if not isinstance(stats, dict):
        raise RuntimeError("Missing connector cache-source evidence")
    gpu = stats.get("num_vllm_cached_tokens")
    cpu = stats.get("num_lmcache_extra_cached_tokens")
    if type(gpu) is not int or type(cpu) is not int or min(gpu, cpu) < 0 or gpu + cpu != cached:
        raise RuntimeError(f"Inconsistent GPU/CPU hit accounting: {stats}, total={cached}")
    return gpu, cpu


def cpu_budget_bytes():
    """LMCache L1 size: STATEVALUE_CPU_CACHE_GB (default 4), as statevalue.sh starts it."""
    return int(os.environ.get("STATEVALUE_CPU_CACHE_GB", "4")) * 2**30


class CpuTier:
    def __init__(self, output, gpu_bytes, revision):
        if any(port_busy(p) for p in (5555, 8080)):
            raise RuntimeError("LMCache ports occupied; refusing to reuse an unowned CPU tier")
        (output / "services").mkdir(exist_ok=True)
        self.services = Services(output, gpu_bytes, revision)
        self.log_path = None

    def start(self):
        self.services.launch("lmcache")
        self.services.wait_ready("lmcache")
        self.wait_idle()
        self.log_path = self.services.log("lmcache")

    def wait_idle(self, timeout=60):
        deadline, stable = time.monotonic() + timeout, 0
        while time.monotonic() < deadline:
            if not self.services.processes or self.services.processes[0][1].poll() is not None:
                raise RuntimeError("Owned LMCache process exited")
            try:
                status = json_request(CPU_URL + "/status")
                l1 = l1_state(status)
                if l1.get("memory_configured_bytes") != cpu_budget_bytes():
                    raise RuntimeError("CPU budget differs from STATEVALUE_CPU_CACHE_GB (default 4 GiB)")
                idle = status["active_sessions"] == 0 and all(l1[k] == 0 for k in
                    ("write_locked_count", "read_locked_count", "temporary_count"))
                stable = stable + 1 if idle else 0
                if stable >= 2:
                    return status
            except (OSError, KeyError):
                pass
            time.sleep(.01)
        raise TimeoutError("CPU transfers/locks did not settle")

    def clear(self):
        self.wait_idle()
        result = json_request(CPU_URL + "/cache/clear", "POST", {"tier": "l1", "force": False})
        if result.get("status") != "ok":
            raise RuntimeError("CPU clear not acknowledged")
        state = self.wait_idle()
        if l1_state(state)["total_object_count"] != 0:
            raise RuntimeError("CPU trial did not start cold")

    def begin(self):
        status = self.wait_idle()
        return self.log_path.stat().st_size, status

    def complete(self, offset):
        status = self.wait_idle()
        with self.log_path.open("rb") as stream:
            stream.seek(offset)
            log = stream.read().decode(errors="replace")
        return transfer_stats(log), status, log

    def close(self):
        self.services.close()
