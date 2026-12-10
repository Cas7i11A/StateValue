"""Real-GPU minimal pilot: native block LRU versus StateValue eviction order."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import fcntl
import json
import math
import itertools
from pathlib import Path
import statistics
import time
import traceback

from statevalue.cache.live_priority import LivePriority
from statevalue.cache.cpu_tier import CpuTier, split_cached_tokens
from statevalue.cache.actions import l1_state
from statevalue.paths import PROJECT_ROOT, runtime_sources, snapshot_sources
from statevalue.policies.statevalue import RecoveryCosts
from statevalue.workloads.trace import file_sha256


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def run(args):
    print("Importing torch and vLLM for the live pilot", flush=True)
    import torch
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    if args.output.exists():
        raise ValueError("Choose a fresh output directory")
    args.output.mkdir(parents=True)
    source = json.loads(args.plan.read_text())
    plan_steps = source["sessions"][0]["steps"]
    prefixes = [source["prompts"][s["prompt_ref"]] for s in plan_steps[:3]]
    suffix = source["prompts"][plan_steps[-1]["prompt_ref"]][-16:]
    model = json.loads(args.return_model.read_text())
    costs = RecoveryCosts(json.loads(args.costs.read_text()))
    names = runtime_sources()
    cpu_enabled = args.cpu_cache == "lmcache"
    policies = ["lru", "statevalue", "offload_all"] if cpu_enabled else ["lru", "statevalue"]
    config = dict(kind="live_gpu_policy_pilot", cpu_budget_bytes=4 * 2**30 if cpu_enabled else 0,
                  cpu_cache_mode=args.cpu_cache, policies=policies,
                  cpu_admission="common LMCache write-through; offload reuses confirmed resident CPU copies" if cpu_enabled else "disabled",
                  baseline="vLLM native block LRU; order unchanged; common instrumentation",
                  method="StateValue probability*GPU-vs-available-fallback saving/prefix bytes; reorder only zero-ref free blocks",
                  gpu_kv_bytes=args.gpu_bytes, repeats=args.repeats, excluded_warmup_rounds=args.warmups,
                  model=source["model"], output_tokens=32, dtype="half", seed=42,
                  inference_mode="vLLM synchronous in-process engine; eager execution; one request at a time",
                  timing="engine add_request to first token and finished output; not HTTP TTFT",
                  workload="controlled independent prefixes A/B/C; fixed synthetic tool labels; no real tool execution",
                  scenarios=["pressure_fast_return", "pressure_slow_return", "fits_control"],
                  inputs={str(p): file_sha256(p) for p in (args.plan, args.return_model, args.costs)},
                  sources={n: file_sha256(PROJECT_ROOT / n) for n in names},
                  gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    write_json(args.output / "config.json", config)
    snapshot_sources(args.output / "source", names)
    rows, trial_records, llm, controller, tier = [], [], None, None, None
    try:
        extra = {}
        if cpu_enabled:
            tier = CpuTier(args.output, args.gpu_bytes, source["model"]["revision"])
            tier.start()
            extra["kv_transfer_config"] = {
                "kv_connector": "LMCacheMPConnector",
                "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
                "kv_role": "kv_both", "kv_connector_extra_config": {
                    "lmcache.mp.host": "127.0.0.1", "lmcache.mp.port": 5555}}
        print("Loading real GPU model", flush=True)
        llm = LLM(model=source["model"]["name"], revision=source["model"]["revision"],
                  tokenizer_revision=source["model"]["revision"], dtype="half", tensor_parallel_size=1,
                  enable_prefix_caching=True, block_size=16, max_model_len=8192,
                  kv_cache_memory_bytes=args.gpu_bytes, max_num_seqs=1,
                  max_num_batched_tokens=8192, enforce_eager=True, disable_log_stats=False,
                  safetensors_load_strategy="eager", seed=42, **extra)
        engine = llm.llm_engine
        core = engine.engine_core.engine_core
        scheduler = core.scheduler
        controller = LivePriority(scheduler, model, costs)
        pool = controller.pool
        if pool.hash_block_size != 16:
            raise RuntimeError("Pilot requires 16-token blocks")
        config.update(actual_blocks=pool.num_gpu_blocks,
                      usable_gpu_capacity_tokens=(pool.num_gpu_blocks - 1) * 16)
        usable = config["usable_gpu_capacity_tokens"]
        if not (2 * (4096 + 32) < usable < 3 * 4096 and 3 * (2048 + 32) < usable):
            raise RuntimeError("Cache capacity does not create the intended pressure/control cases")
        write_json(args.output / "config.json", config)
        params = SamplingParams(temperature=0, max_tokens=32, min_tokens=32,
                                ignore_eos=True, seed=42, output_kind=RequestOutputKind.DELTA,
                                extra_args={"kv_transfer_params": {"cached_token_stats": True}} if cpu_enabled else None)

        def request(tokens, label, context_key, confirm_prefix):
            offset = len(controller.records)
            hook_before, policy_before = controller.hook_ms, controller.policy_ms
            cpu_before = tier.begin() if tier is not None else None
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            request_id = engine.add_request(label, {"prompt_token_ids": tokens}, params)
            first, generated, cached, preemptions, transfer = None, [], None, None, None
            while engine.has_unfinished_requests():
                for output in engine.step():
                    if output.request_id != label:
                        raise RuntimeError("Unexpected request in exclusive engine")
                    for completion in output.outputs:
                        if completion.token_ids and first is None:
                            first = time.perf_counter() - started
                        generated.extend(completion.token_ids)
                    if output.num_cached_tokens is not None:
                        cached = output.num_cached_tokens
                    if output.metrics is not None:
                        preemptions = output.metrics.num_preemptions
                    if output.kv_transfer_params is not None:
                        transfer = output.kv_transfer_params
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            # In-process engines need an explicit empty step to deliver finished
            # IDs to the worker and drain deferred block frees between trials.
            settle_start = time.perf_counter()
            deadline = time.monotonic() + 60
            while scheduler.has_requests() and time.monotonic() < deadline:
                engine.step()
                time.sleep(.001)
            if scheduler.has_requests():
                raise RuntimeError("Owned engine did not settle after completion")
            if first is None or cached is None or len(generated) != 32 or preemptions is None:
                raise RuntimeError(f"Missing timing/cache/output evidence: first={first}, cached={cached}, n={len(generated)}, preemptions={preemptions}")
            cpu_fields = dict(cpu_restore_tokens=None, cpu_restore_status="not_applicable_cpu_budget_zero",
                              cpu_store_tokens=None, cpu_store_server_ms=None, cpu_restore_server_ms=None,
                              cpu_drain_ms=None, cpu_resident_bytes=None, cpu_resident_objects=None,
                              storage_inclusive_latency_ms=None)
            gpu = cached
            if tier is not None:
                gpu, cpu = split_cached_tokens(cached, transfer)
                stats, status, cpu_log = tier.complete(cpu_before[0])
                if stats["restore_tokens"] != cpu:
                    raise RuntimeError(f"CPU restore counter/log mismatch: {cpu} vs {stats}")
                prefix_length = len(controller.contexts[context_key]["tokens"])
                if confirm_prefix:
                    if stats["store_tokens"] < prefix_length:
                        raise RuntimeError("CPU storage of the full independent prefix is not confirmed")
                    controller.contexts[context_key]["cpu_copy"] = True
                l1 = l1_state(status)
                cpu_fields.update(cpu_restore_tokens=cpu, cpu_restore_status="verified_connector_and_server_log",
                                  cpu_store_tokens=stats["store_tokens"], cpu_store_server_ms=stats["store_server_ms"],
                                  cpu_restore_server_ms=stats["restore_server_ms"],
                                  cpu_drain_ms=(time.perf_counter() - settle_start) * 1000,
                                  cpu_resident_bytes=l1["memory_used_bytes"],
                                  cpu_resident_objects=l1["total_object_count"],
                                  storage_inclusive_latency_ms=(time.perf_counter() - started) * 1000)
                (args.output / "cpu-requests").mkdir(exist_ok=True)
                (args.output / "cpu-requests" / (label + ".log")).write_text(cpu_log)
            allocations = controller.records[offset:]
            evicted = [b for record in allocations for b in record["selected"] if b["cached"]]
            return dict(label=label, prompt_tokens=len(tokens), output_tokens=len(generated),
                        ttft_ms=first * 1000, latency_ms=elapsed * 1000,
                        gpu_hit_tokens=gpu, total_cached_tokens=cached,
                        computed_prefill_tokens=len(tokens) - cached, **cpu_fields,
                        preemptions=preemptions, evicted_cached_blocks=len(evicted),
                        evicted_prefix_blocks=sum(b["context"] is not None for b in evicted),
                        hook_ms=controller.hook_ms - hook_before,
                        decision_ms=controller.policy_ms - policy_before,
                        cached_gpu_bytes=sum(b.block_hash is not None for b in pool.blocks) * 16 * costs.model["kv_bytes_per_token"],
                        torch_allocated_bytes=torch.cuda.memory_allocated(),
                        torch_reserved_bytes=torch.cuda.memory_reserved(),
                        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())

        for stage, rounds in (("warmup", args.warmups), ("measurement", args.repeats)):
            print(f"STAGE_BEGIN {stage}", flush=True)
            for repeat in range(rounds):
                for scenario in config["scenarios"]:
                    length = 2048 if scenario == "fits_control" else 4096
                    target = "B" if scenario == "pressure_slow_return" else "A"
                    contexts = {key: dict(tokens=prefixes[i][:length], tool_type="*Search" if key == "A" else "*Wait/Poll")
                                for i, key in enumerate(("A", "B", "C"))}
                    orders = list(itertools.permutations(policies))
                    arms = orders[repeat % len(orders)]
                    for policy in arms:
                        if not engine.reset_prefix_cache():
                            raise RuntimeError("Cold reset refused")
                        if tier is not None:
                            tier.clear()
                        controller.reset(policy, contexts)
                        trial = dict(stage=stage, repeat=repeat, scenario=scenario, policy=policy,
                                     prefix_tokens=length, returning_context=target)
                        trial_start = time.perf_counter()
                        requests = []
                        for key in ("A", "B", "C", target):
                            returning = len(requests) == 3
                            tokens = contexts[key]["tokens"] + (suffix if returning else [])
                            result = request(tokens, f"{stage}-{repeat}-{scenario}-{policy}-{len(requests)}", key, not returning)
                            if result["preemptions"] != 0:
                                raise RuntimeError("Active request preemption invalidates the serial pilot")
                            if not returning and result["total_cached_tokens"] != 0:
                                raise RuntimeError("Independent cold primer unexpectedly hit")
                            result.update(offload_control_ms=0.0, offload_invalidated_blocks=0)
                            if policy == "offload_all":
                                result.update(controller.offload_all())
                                result["cached_gpu_bytes"] = sum(b.block_hash is not None for b in pool.blocks) * 16 * costs.model["kv_bytes_per_token"]
                            result.update(**trial, role="return" if returning else "prime", context=key)
                            requests.append(result)
                            rows.append(result)
                            time.sleep(args.gap_s)
                        trial.update(wall_ms=(time.perf_counter() - trial_start) * 1000,
                                     residency=controller.residency(),
                                     return_gpu_hit_tokens=requests[-1]["gpu_hit_tokens"],
                                     return_ttft_ms=requests[-1]["ttft_ms"],
                                     return_latency_ms=requests[-1]["latency_ms"],
                                     total_computed_prefill_tokens=sum(r["computed_prefill_tokens"] for r in requests),
                                     decision_ms=sum(r["decision_ms"] for r in requests),
                                     allocations=list(controller.records))
                        if scenario == "fits_control" and policy != "offload_all" and requests[-1]["gpu_hit_tokens"] != length:
                            raise RuntimeError("No-pressure control failed GPU reuse")
                        if policy == "offload_all" and (requests[-1]["gpu_hit_tokens"] != 0 or requests[-1]["cpu_restore_tokens"] != length):
                            raise RuntimeError("Always-offload did not produce full CPU restoration")
                        trial_records.append(trial)
                        write_json(args.output / "trials.json", trial_records)
                        with (args.output / "requests.csv").open("w") as stream:
                            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                            writer.writeheader(); writer.writerows(rows)
                        print(f"{stage} {repeat} {scenario} {policy}: return GPU={requests[-1]['gpu_hit_tokens']}/{length}, TTFT={requests[-1]['ttft_ms']:.2f}ms", flush=True)
        summary = dict(passed=True, completed_requests=len(rows),
                       measurement_requests=sum(r["stage"] == "measurement" for r in rows),
                       measurement_trials=sum(t["stage"] == "measurement" for t in trial_records),
                       tests="fixed output counts, cache evidence, zero active preemptions, no-pressure GPU reuse",
                       scenarios={})
        for scenario in config["scenarios"]:
            arms = {}
            for policy in policies:
                trials = [t for t in trial_records if t["stage"] == "measurement" and t["scenario"] == scenario and t["policy"] == policy]
                samples = [r for r in rows if r["stage"] == "measurement" and r["scenario"] == scenario and r["policy"] == policy]
                arms[policy] = dict(n=len(trials), return_ttft_median_ms=statistics.median(t["return_ttft_ms"] for t in trials),
                                    return_latency_median_ms=statistics.median(t["return_latency_ms"] for t in trials),
                                    return_gpu_hit_tokens_mean=statistics.mean(t["return_gpu_hit_tokens"] for t in trials),
                                    return_cpu_restore_tokens_mean=statistics.mean(r["cpu_restore_tokens"] or 0 for r in samples if r["role"] == "return"),
                                    computed_prefill_tokens_total=sum(r["computed_prefill_tokens"] for r in samples),
                                    cached_blocks_evicted=sum(r["evicted_cached_blocks"] for r in samples),
                                    decision_ms_total=sum(r["decision_ms"] for r in samples),
                                    hook_ms_total=sum(r["hook_ms"] for r in samples),
                                    request_ttft_p95_ms=sorted(r["ttft_ms"] for r in samples)[math.ceil(.95 * len(samples)) - 1],
                                    request_latency_p95_ms=sorted(r["latency_ms"] for r in samples)[math.ceil(.95 * len(samples)) - 1])
            summary["scenarios"][scenario] = arms
        write_json(args.output / "summary.json", summary)
        return summary
    except Exception as exc:
        write_json(args.output / "summary.json", dict(passed=False, error=f"{type(exc).__name__}: {exc}", completed_requests=len(rows)))
        (args.output / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        if controller is not None:
            controller.close()
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        if tier is not None:
            tier.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PROJECT_ROOT / "runs/plans/native-lru-probe-v2.json")
    parser.add_argument("--return-model", type=Path, default=PROJECT_ROOT / "experiments/statevalue_policy/return_model.json")
    parser.add_argument("--costs", type=Path, default=PROJECT_ROOT / "experiments/recovery_cost_profile/results.json")
    parser.add_argument("--gpu-bytes", type=int, default=256 * 2**20)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--gap-s", type=float, default=.05)
    parser.add_argument("--cpu-cache", choices=["none", "lmcache"], default="none")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0 or args.gap_s < 0:
        parser.error("Invalid repetitions/gap")
    (PROJECT_ROOT / ".cache").mkdir(exist_ok=True)
    with (PROJECT_ROOT / ".cache/live-policy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
