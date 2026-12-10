"""Capacity-constrained offline replay; path costs do not shift the fixed timeline."""
from collections import Counter
from dataclasses import dataclass
import math

from statevalue.policies.statevalue import nonnegative, predict
from statevalue.policies.baselines import BASELINE_POLICIES, ttl_expired, mean_duration_priority
from statevalue.simulation.policies import Candidate, choose
from statevalue.simulation.workload import event_stream


@dataclass
class Resident:
    context_id: str
    session_id: str
    tokens: int
    size: int
    gpu: bool = False
    cpu: bool = False
    active: bool = False
    idle_since: float = 0
    last_gpu_use: float = 0
    last_cpu_use: int = 0
    tool: str = "unknown"
    previous_gap_s: float = None


class Simulator:
    def __init__(self, costs, model, policy, gpu_bytes, cpu_bytes=0,
                 mode="write_through", write_ms_per_mib=0,
                 offload_control_ms=0, discard_control_ms=0, audit=False, *, ttl_s=10, mean_waits=None):
        if policy not in ("lru", "statevalue", "statevalue_no_history", *BASELINE_POLICIES):
            raise ValueError("Unknown policy")
        if mode not in ("write_through", "on_eviction"):
            raise ValueError("Unknown CPU admission mode")
        if type(gpu_bytes) is not int or gpu_bytes <= 0 or type(cpu_bytes) is not int or cpu_bytes < 0:
            raise ValueError("GPU capacity must be a positive integer; CPU capacity a nonnegative integer")
        for name, value in (("write_ms_per_mib", write_ms_per_mib), ("offload_control_ms", offload_control_ms),
                            ("discard_control_ms", discard_control_ms)):
            nonnegative(value, name)
        if mode == "write_through" and write_ms_per_mib != 0:
            raise ValueError("Write-through comparison measures recovery only; use on_eviction for write-cost sensitivity")
        self.ttl_s = nonnegative(ttl_s, "ttl_s")
        self.mean_waits = mean_waits
        if policy == "mean_duration" and mean_waits is None:
            raise ValueError("Mean-duration baseline requires fitted wait statistics")
        self.costs, self.model, self.policy = costs, model, policy
        self.gpu_capacity, self.cpu_capacity = gpu_bytes, cpu_bytes
        self.mode, self.write_rate = mode, write_ms_per_mib
        self.offload_control, self.discard_control = offload_control_ms, discard_control_ms
        self.states, self.counts, self.audit = {}, Counter(), audit
        self.requests, self.actions = [], []
        self.gpu_used = self.cpu_used = self.cpu_clock = 0
        self.write_ms = self.control_ms = 0.0
        self.gpu_peak = self.cpu_peak = 0
        self.forecast_cache = {}
        self.used = False

    def forecast(self, state, now):
        key = (state.context_id, now)
        if key not in self.forecast_cache:
            # Active prefixes cannot be GPU victims. Their next idle features
            # are not visible until completion; use a conservative CPU value.
            result = (dict(probability=1.0, source="active") if state.active else
                      predict(self.model, state.tool, max(0, now - state.idle_since),
                              state.previous_gap_s, use_history=self.policy != "statevalue_no_history"))
            self.forecast_cache[key] = result
        return self.forecast_cache[key]

    def cpu_victims(self, incoming):
        if incoming.cpu:
            return []
        if incoming.size > self.cpu_capacity:
            return None
        need = max(0, self.cpu_used + incoming.size - self.cpu_capacity)
        if need == 0:
            return []
        victims, freed = [], 0
        for state in sorted((s for s in self.states.values() if s.cpu),
                            key=lambda s: (s.last_cpu_use, s.context_id)):
            if freed >= need:
                break
            victims.append(state)
            freed += state.size
        return victims

    def store_cpu(self, state):
        if state.cpu:
            return
        victims = self.cpu_victims(state)
        if victims is None:
            raise ValueError("Cannot admit oversized CPU prefix")
        for victim in victims:
            victim.cpu = False
            self.cpu_used -= victim.size
            self.counts["cpu_evictions"] += 1
        state.cpu = True
        self.cpu_used += state.size
        self.cpu_clock += 1
        state.last_cpu_use = self.cpu_clock
        self.counts["cpu_writes"] += 1
        self.write_ms += state.size / 2**20 * self.write_rate

    def fallback(self, state, now):
        if self.policy in ("lru", *BASELINE_POLICIES):
            # All baselines use the same CPU admission rule as LRU.
            feasible = state.cpu or (self.mode == "on_eviction" and state.size <= self.cpu_capacity)
            action = "offload" if feasible else "discard"
            if self.policy in ("lru", "fixed_ttl"):
                return action, 0.0
            latency = self.costs.at(state.tokens)
            control = self.offload_control if feasible else self.discard_control
            size_mib = state.size / 2**20
            write = size_mib * self.write_rate if feasible and not state.cpu else 0
            saving = latency[action] - latency["retain"] + control + write
            return action, mean_duration_priority(self.mean_waits, state.tool, saving, size_mib)
        latency = self.costs.at(state.tokens)
        p = self.forecast(state, now)["probability"]
        discard = p * latency["discard"] + self.discard_control
        offload = math.inf
        victims = self.cpu_victims(state)
        if state.cpu or (self.mode == "on_eviction" and victims is not None):
            write = 0 if state.cpu else state.size / 2**20 * self.write_rate
            # Estimate harm from removing existing CPU copies. GPU-resident
            # copies are redundant now; future cascading effects remain heuristic.
            replacement = sum(self.forecast(v, now)["probability"] *
                              max(0, self.costs.at(v.tokens)["discard"] - self.costs.at(v.tokens)["offload"])
                              for v in (victims or []) if not v.gpu and not v.active)
            offload = write + self.offload_control + p * latency["offload"] + replacement
        action = "offload" if offload < discard else "discard"
        penalty = (offload if action == "offload" else discard) - p * latency["retain"]
        return action, penalty / (state.size / 2**20)

    def make_room(self, incoming, now):
        while self.gpu_used + incoming.size > self.gpu_capacity:
            candidates = []
            for state in self.states.values():
                if state.gpu and not state.active:
                    action, score = self.fallback(state, now)
                    candidates.append(Candidate(state.context_id, state.last_gpu_use, score, action))
            selected = choose(self.policy, candidates)
            self.evict(self.states[selected.context_id], selected.action, selected.score_ms_per_mib, now)

    def evict(self, state, action, priority, now, reason="capacity"):
        if action == "offload":
            if not state.cpu:
                self.store_cpu(state)
            self.control_ms += self.offload_control
        else:
            if state.cpu:
                state.cpu = False
                self.cpu_used -= state.size
                self.counts["explicit_cpu_discards"] += 1
            self.control_ms += self.discard_control
        state.gpu = False
        self.gpu_used -= state.size
        self.counts["gpu_evictions"] += 1
        if reason == "ttl":
            self.counts["ttl_expirations"] += 1
        self.counts[action] += 1
        if self.audit:
            forecast = (dict(probability=None, source=None) if self.policy in BASELINE_POLICIES
                        else self.forecast(state, now))
            self.actions.append(dict(time_s=now, context_id=state.context_id, action=action,
                                     score_ms_per_mib=(None if self.policy in BASELINE_POLICIES else priority),
                                     retention_priority=priority, reason=reason,
                                     probability=forecast["probability"],
                                     probability_source=forecast["source"]))

    def run(self, requests):
        if self.used:
            raise ValueError("Construct a fresh simulator for every run")
        self.used = True
        events = event_stream(requests)
        for request in requests:
            self.costs.at(request.prefix_tokens)
            if request.prefix_tokens * self.costs.model["kv_bytes_per_token"] > self.gpu_capacity:
                raise ValueError("A prefix exceeds GPU capacity")
        for now, _, context, _, kind, request in events:
            self.forecast_cache.clear()
            state = self.states.get(context)
            if kind == "idle":
                if not state or not state.active:
                    raise ValueError("Completion without active prefix")
                state.active = False
                state.idle_since = state.last_gpu_use = now
                state.tool = request.tool_type
                state.previous_gap_s = request.previous_template_gap_s
                self.counts["retain_at_idle"] += 1
                if self.mode == "write_through" and self.cpu_capacity >= state.size:
                    self.store_cpu(state)
            else:
                if self.policy == "fixed_ttl":
                    for idle in self.states.values():
                        if idle.gpu and not idle.active and ttl_expired(now - idle.idle_since, self.ttl_s):
                            action, priority = self.fallback(idle, now)
                            self.evict(idle, action, priority, now, reason="ttl")
                compulsory = state is None
                if compulsory:
                    size = request.prefix_tokens * self.costs.model["kv_bytes_per_token"]
                    state = Resident(context, request.session_id, request.prefix_tokens, size)
                    self.states[context] = state
                if state.active:
                    raise ValueError("An active context cannot issue a second request")
                path = "retain" if state.gpu else "offload" if state.cpu else "discard"
                recovery_ms = self.costs.at(state.tokens)[path]
                if path == "offload":
                    self.cpu_clock += 1
                    state.last_cpu_use = self.cpu_clock
                # Pin returning state BEFORE any eviction; its CPU copy may be
                # removed after the instantaneous read, but its GPU cannot be.
                state.active = True
                if not state.gpu:
                    self.make_room(state, now)
                    state.gpu = True
                    self.gpu_used += state.size
                state.last_gpu_use = now
                self.counts["requests"] += 1
                self.counts[path + "_requests"] += 1
                self.requests.append(dict(time_s=now, context_id=context, session_id=request.session_id,
                                          request_index=request.index, compulsory=compulsory,
                                          path=path, estimated_recovery_ms=recovery_ms))
            self.gpu_peak = max(self.gpu_peak, self.gpu_used)
            self.cpu_peak = max(self.cpu_peak, self.cpu_used)
            if not (0 <= self.gpu_used <= self.gpu_capacity and 0 <= self.cpu_used <= self.cpu_capacity):
                raise AssertionError("Cache capacity violation")
        if any(s.active for s in self.states.values()):
            raise AssertionError("Unfinished request")
        returning = [r for r in self.requests if not r["compulsory"]]
        recovery = sum(r["estimated_recovery_ms"] for r in self.requests)
        repeat_cost = sum(r["estimated_recovery_ms"] for r in returning)
        return dict(policy=self.policy, mode=self.mode, gpu_bytes=self.gpu_capacity, cpu_bytes=self.cpu_capacity,
                    write_ms_per_mib=self.write_rate, counts=dict(self.counts), returning_requests=len(returning),
                    compulsory_requests=len(self.requests) - len(returning),
                    recovery_ms=recovery, returning_recovery_ms=repeat_cost,
                    mean_returning_recovery_ms=repeat_cost / len(returning) if returning else None,
                    assumed_write_ms=self.write_ms, assumed_control_ms=self.control_ms,
                    modeled_total_ms=recovery + self.write_ms + self.control_ms,
                    peak_gpu_bytes=self.gpu_peak, peak_cpu_bytes=self.cpu_peak,
                    returning_path_counts=dict(Counter(r["path"] for r in returning)))
