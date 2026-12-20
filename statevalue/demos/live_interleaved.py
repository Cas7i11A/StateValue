"""Matched live GPU comparison of idle prefix retention policies."""
import argparse
import csv
import fcntl
import os
import socket
import json
import math
from pathlib import Path
import statistics
import time
import traceback
import random
import hashlib
import heapq

from statevalue.baselines.workload import synthetic_tokens, digest

from statevalue.cache.live_priority import (
    FULL_PREFIX_POLICY, FULL_PREFIX_RESTORE_BONUS_MS, LivePriority, MARGINAL_POLICY,
    MARGINAL_AUDIT_WINDOWS, MARGINAL_MIN_SAVING_MS, MARGINAL_RESTORE_ENTRY_MS, MARGINAL_RESTORE_MS_PER_TOKEN,
    MARGINAL_WINDOW_BLOCKS, ORACLE_NO_END_POLICY, ORACLE_POLICIES, ORACLE_POLICY, SCORING_ONLY_POLICY, TAIL_FIX_POLICY,
    SEQUENCE_POLICIES,
)
from statevalue.cache.cpu_tier import CpuTier, cpu_budget_bytes, split_cached_tokens
from statevalue.cache.actions import l1_state
from statevalue.paths import PROJECT_ROOT, runtime_sources, snapshot_sources
from statevalue.policies.baselines import (ADAPTIVE_TTL_POLICY, LIVE_BASELINE_POLICIES, coverage_quantile,
                                          fit_adaptive_ttls, fit_mean_waits)
from statevalue.policies.sequence_model import SequenceModel, sequences
from statevalue.policies.statevalue import RecoveryCosts, fit, nonnegative, training_rows
from statevalue.demos.live_recovery import run_sweep, TOKEN_COUNTS, PREFIX_TOKENS
from statevalue.workloads.live_trace import make_trace_workloads
from statevalue.workloads.trace import file_sha256


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_frozen_trace_workloads(directory, plan, trace_sources, seeds):
    """Reuse a digest-checked cohort prefix from a prior held-out replay."""
    config = json.loads((directory / "config.json").read_text())
    workloads = json.loads((directory / "workloads.json").read_text())
    if not config.get("trace_audit") or digest(workloads) != config["workload_sha256"]:
        raise ValueError("Frozen replay needs a matching held-out workload and trace audit")
    prior_inputs = list(config["inputs"].items())
    prior_traces = prior_inputs[-len(trace_sources):]
    for (path, sha), expected in zip(prior_traces, trace_sources, strict=True):
        if Path(path).resolve() != expected.resolve() or sha != file_sha256(expected):
            raise ValueError(f"Frozen replay trace input differs: {expected}")
    plan_hash = next((sha for path, sha in prior_inputs if Path(path).resolve() == plan.resolve()), None)
    if plan_hash != file_sha256(plan):
        raise ValueError("Frozen replay plan differs from the original")
    selected = workloads[:len(seeds)]
    if [workload["seed"] for workload in selected] != seeds:
        raise ValueError("Seeds must select an ordered prefix of the frozen cohorts")
    audit = dict(config["trace_audit"], evaluated_sessions=sum(len(w["contexts"]) for w in selected))
    return selected, audit


def run(args):
    print("Importing torch and vLLM for the live pilot", flush=True)
    import torch
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    if args.output.exists():
        raise ValueError("Choose a fresh output directory")
    source = json.loads(args.plan.read_text())
    if args.model_from:
        # Serve another model on the same frozen token IDs; --plan stays the digest-checked original.
        override = json.loads(args.model_from.read_text())
        if digest(override["prompts"]) != digest(source["prompts"]):
            raise ValueError("--model-from must keep the token IDs of --plan")
        source["model"] = override["model"]
    model = json.loads(args.return_model.read_text())
    costs = RecoveryCosts(json.loads(args.costs.read_text()))
    if costs.model["name"] != source["model"]["name"]:
        raise ValueError("Recovery costs were measured on a different model")
    names = runtime_sources()
    cpu_enabled = args.cpu_cache == "lmcache"
    policies = args.policies
    mean_waits = None
    inputs = [args.plan, args.return_model, args.costs] + ([args.model_from] if args.model_from else [])
    calibration = None
    if args.mean_waits_from:
        calibrated = json.loads(args.mean_waits_from.read_text())
        mean_waits = calibrated.get("mean_waits")
        if not isinstance(mean_waits, dict) or not isinstance(mean_waits.get("by_tool_s"), dict):
            raise ValueError("Expected a previous run config with fitted mean waits")
        nonnegative(mean_waits.get("pooled_s"), "pooled mean wait")
        for value in mean_waits["by_tool_s"].values():
            nonnegative(value, "tool mean wait")
        if args.heldout_trace:
            source_hash = file_sha256(args.calibration_exclude)
            if source_hash not in calibrated.get("inputs", {}).values():
                raise ValueError("Frozen mean waits config does not include the excluded calibration file")
        inputs.append(args.mean_waits_from)
    calibration_paths = sorted(set((args.duration_trace or []) + (args.calibration_trace or [])))
    if calibration_paths:
        rows, _ = training_rows(calibration_paths)
        if not rows:
            raise ValueError("No eligible completed gaps for calibration")
        if args.calibration_trace:
            model = fit(rows, horizon_s=model["horizon_s"])
        if "mean_duration" in policies:
            mean_waits = fit_mean_waits(rows)
        calibration = dict(gaps=len(rows), sessions=len({r["session_id"] for r in rows}),
                           refit_return_model=bool(args.calibration_trace))
        inputs.extend(calibration_paths)
    adaptive_ttls = None
    if ADAPTIVE_TTL_POLICY in policies:
        ttl_paths = sorted(set(args.adaptive_ttl_trace or calibration_paths))
        ttl_rows, _ = training_rows(ttl_paths)
        if not ttl_rows:
            raise ValueError("No eligible completed gaps for adaptive TTL calibration")
        matched = args.adaptive_ttl_quantile is None
        q = coverage_quantile(ttl_rows, args.fixed_ttl) if matched else args.adaptive_ttl_quantile
        adaptive_ttls = dict(fit_adaptive_ttls(ttl_rows, q), gaps=len(ttl_rows),
                             sources=[str(path) for path in ttl_paths],
                             rule=(f"Per-tool gap quantile q; q is the share of calibration gaps shorter than the "
                                   f"{args.fixed_ttl:g} s fixed TTL, so both TTLs cover the same share overall"
                                   if matched else "Per-tool gap quantile q, set on the command line") +
                                  "; tools with fewer than 20 gaps or 3 sessions use the pooled quantile")
        # A held-out replay already records its calibration file among the trace inputs.
        if not args.heldout_trace:
            inputs.extend(path for path in ttl_paths if path not in inputs)
    sequence_model = None
    if set(SEQUENCE_POLICIES) & set(policies):
        # Fitted on the calibration day only, like the frozen return table.
        sequence_model = SequenceModel(sequences([args.calibration_exclude]))
    steps = None if args.steps_per_session == 0 else args.steps_per_session
    trace_audit = None
    if args.recovery_sweep:
        workloads = []
    elif args.heldout_trace:
        trace_sources = (args.heldout_trace, args.calibration_exclude, *args.evaluation_exclude)
        if args.frozen_workload_from:
            workloads, trace_audit = load_frozen_trace_workloads(
                args.frozen_workload_from, args.plan, trace_sources, args.seeds)
        else:
            workloads, trace_audit = make_trace_workloads(
                source, args.heldout_trace, args.calibration_exclude, args.seeds, costs.lengths[0], costs.lengths[-1],
                args.evaluation_exclude, steps_per_session=steps)
        inputs.extend(trace_sources)
    else:
        workloads = [make_workload(source, seed, mix) for seed in args.seeds for mix in args.mixes]
    args.output.mkdir(parents=True)
    write_json(args.output / "workloads.json", workloads)
    config = dict(kind="live_gpu_interleaved_policy_comparison", cpu_budget_bytes=cpu_budget_bytes() if cpu_enabled else 0,
                  cpu_cache_mode=args.cpu_cache, policies=policies,
                  reference_policy=args.reference_policy,
                  full_prefix_restore_bonus_ms=FULL_PREFIX_RESTORE_BONUS_MS if FULL_PREFIX_POLICY in policies else None,
                  fixed_ttl_s=args.fixed_ttl, mean_waits=mean_waits, adaptive_ttls=adaptive_ttls, calibration=calibration,
                  policy_clock=args.policy_clock, functional_checks=args.functional_checks,
                  cpu_admission="common LMCache write-through; offload reuses confirmed resident CPU copies" if cpu_enabled else "disabled",
                  baseline="vLLM native block LRU; order unchanged; common instrumentation",
                  method="StateValue uses return probability times recovery saving, divided by prefix MiB. The no-size variant omits the divisor. The fixed probability variant looks up age zero. Only zero-reference blocks are reordered.",
                  gpu_kv_bytes=args.gpu_bytes, repeats=args.repeats, excluded_warmup_rounds=args.warmups,
                  model=source["model"], output_tokens=32, dtype="half", seed=42,
                  inference_mode="vLLM synchronous in-process engine; eager execution; one request at a time",
                  timing="request path through first token and finished output, including TTL expiry before submission",
                  workload="16 independent synthetic sessions; uniform4096 or balanced512/1024/2048/4096 prefixes; synthetic tool labels and return ordering",
                  scenarios=list(dict.fromkeys(w["mix"] for w in workloads)), arm_order=args.arm_order, workload_seeds=args.seeds,
                  trace_audit=trace_audit,
                  measurement_pairs_per_workload=2 if args.arm_order == "counterbalanced" else 1, sessions_per_workload=16,
                  requests_per_session=args.steps_per_session if args.steps_per_session else "whole tool chain",
                  sequence_model=(dict(fitted_on=str(args.calibration_exclude),
                                       forms={p: SEQUENCE_POLICIES[p] for p in policies if p in SEQUENCE_POLICIES},
                                       **sequence_model.summary()) if sequence_model else None),
                  workload_sha256=digest(workloads),
                  ordering=("Synthetic event timestamps set the policy clock. Requests start and finish at the same logical "
                            "timestamp; CUDA inference is timed in real time. All primes occur at logical time zero."
                            if args.policy_clock == "logical" else
                            "Synthetic timestamps set order; the policy uses elapsed wall time."),
                  inputs={str(p): file_sha256(p) for p in inputs},
                  sources={n: file_sha256(PROJECT_ROOT / n) for n in names},
                  gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    if args.frozen_workload_from:
        config["frozen_workload_from"] = str(args.frozen_workload_from)
        for name in ("config.json", "workloads.json"):
            path = args.frozen_workload_from / name
            config["inputs"][str(path)] = file_sha256(path)
    if SCORING_ONLY_POLICY in policies:
        config["method"] += " The scoring-only arm computes StateValue scores and preserves native LRU allocation order."
    if ORACLE_NO_END_POLICY in policies:
        config["method"] += (" The no-end oracle uses the same label while a later request exists in the session"
                             " and the fitted forecast after the final replayed request.")
    if set(ORACLE_POLICIES) & set(policies):
        config["oracle_horizon_s"] = model["horizon_s"]
        config["method"] += (" The oracle substitutes a binary label for the next observed return"
                             " within the same horizon, on the same logical clock.")
    if MARGINAL_POLICY in policies:
        config["method"] += " Marginal StateValue tries one local exchange around the LRU victim boundary."
        config["marginal_restore"] = dict(window_blocks=args.marginal_window_blocks,
                                          min_saving_ms=args.marginal_min_saving_ms,
                                          entry_ms=MARGINAL_RESTORE_ENTRY_MS,
                                          ms_per_token=MARGINAL_RESTORE_MS_PER_TOKEN)
        if args.marginal_audit:
            config["marginal_audit"] = dict(shadow_windows=MARGINAL_AUDIT_WINDOWS,
                                            shadow_min_saving_ms=0.0)
    if args.recovery_sweep:
        config.update(kind="live_partial_cpu_recovery_sweep", target_cpu_tokens=TOKEN_COUNTS,
                      recovery_prefix_tokens=PREFIX_TOKENS, repeats=args.sweep_repeats,
                      workload="One cold 4096-token prime and one return with a 16-token suffix per trial",
                      method="Invalidate an exact suffix of idle GPU prefix blocks after confirming complete CPU storage",
                      ordering="Rotate restore token counts by round and pair each with the full GPU control",
                      policies=["lru"], reference_policy=None, sessions_per_workload=1, requests_per_session=2,
                      excluded_warmup_rounds=args.sweep_warmups)
    if trace_audit:
        config.update(workload="Held-out FreeInference tool chains with synthetic token IDs and a stable shared prefix per session",
                      ordering="Observed end-to-next-start gaps set the logical clock. Session starts are spread within ten seconds. "
                               "Inference takes zero logical time and TTFT is measured in real GPU wall time.")
    write_json(args.output / "config.json", config)
    if args.calibration_trace:
        write_json(args.output / "fitted-return-model.json", model)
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
        logical_time = 0.0
        clock = (lambda: logical_time) if args.policy_clock == "logical" else time.monotonic
        controller = LivePriority(
            scheduler, model, costs, ttl_s=args.fixed_ttl, mean_waits=mean_waits, adaptive_ttls=adaptive_ttls, clock=clock,
            sequence_model=sequence_model, marginal_window_blocks=args.marginal_window_blocks,
            marginal_min_saving_ms=args.marginal_min_saving_ms, marginal_audit=args.marginal_audit,
        )
        pool = controller.pool
        if pool.hash_block_size != 16:
            raise RuntimeError("Pilot requires 16-token blocks")
        config.update(actual_blocks=pool.num_gpu_blocks,
                      usable_gpu_capacity_tokens=(pool.num_gpu_blocks - 1) * 16)
        usable = config["usable_gpu_capacity_tokens"]
        if usable < 4096 + 64:
            raise RuntimeError("Largest request does not fit")
        write_json(args.output / "config.json", config)
        params = SamplingParams(temperature=0, max_tokens=32, min_tokens=32,
                                ignore_eos=True, seed=42, output_kind=RequestOutputKind.DELTA,
                                extra_args={"kv_transfer_params": {"cached_token_stats": True}} if cpu_enabled else None)

        def request(tokens, label, context_key, confirm_prefix, timing=None):
            offset = len(controller.records)
            hook_before, policy_before = controller.hook_ms, controller.policy_ms
            cpu_before = tier.begin() if tier is not None else None
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            if timing is not None:
                timing.start(started)
            expired_blocks = controller.expire_idle_prefixes()
            engine.add_request(label, {"prompt_token_ids": tokens}, params)
            submitted = time.perf_counter()
            first, generated, cached, preemptions, transfer = None, [], None, None, None
            first_step_s = None
            steps_to_first = 0
            while engine.has_unfinished_requests():
                step_outputs = engine.step()
                if first is None:
                    steps_to_first += 1
                    if first_step_s is None:
                        first_step_s = time.perf_counter() - submitted
                for output in step_outputs:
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
            # Without a CPU tier nothing is stored or restored: evicted prefix blocks are recomputed.
            cpu_fields = dict(cpu_restore_tokens=0, cpu_restore_status="cpu_tier_disabled",
                              cpu_store_tokens=0, cpu_store_server_ms=0.0, cpu_restore_server_ms=0.0,
                              cpu_drain_ms=(time.perf_counter() - settle_start) * 1000,
                              cpu_resident_bytes=0, cpu_resident_objects=0,
                              storage_inclusive_latency_ms=(time.perf_counter() - started) * 1000)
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
            timing_fields = timing.metrics() if timing is not None else {}
            allocations = controller.records[offset:]
            evicted = [b for record in allocations for b in record["selected"] if b["cached"]]
            return dict(label=label, prompt_tokens=len(tokens), output_tokens=len(generated),
                        ttft_ms=first * 1000, latency_ms=elapsed * 1000,
                        submit_ms=(submitted-started)*1000, first_step_ms=first_step_s*1000,
                        steps_to_first_token=steps_to_first,
                        gpu_hit_tokens=gpu, total_cached_tokens=cached,
                        computed_prefill_tokens=len(tokens) - cached, **cpu_fields, **timing_fields,
                        preemptions=preemptions, ttl_expired_blocks=expired_blocks, evicted_cached_blocks=len(evicted)+expired_blocks,
                        evicted_prefix_blocks=sum(b["context"] is not None for b in evicted)+expired_blocks,
                        hook_ms=controller.hook_ms - hook_before,
                        decision_ms=controller.policy_ms - policy_before,
                        cached_gpu_bytes=sum(b.block_hash is not None for b in pool.blocks) * 16 * costs.model["kv_bytes_per_token"],
                        torch_allocated_bytes=torch.cuda.memory_allocated(),
                        torch_reserved_bytes=torch.cuda.memory_reserved(),
                        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())

        if args.recovery_sweep:
            summary = run_sweep(args, source, engine, controller, tier, request)
            write_json(args.output / "summary.json", summary)
            return summary

        if args.functional_checks:
            checks_workload = make_workload(source, args.seeds[0], "uniform")
            contexts = dict(list(checks_workload["contexts"].items())[:3])
            keys = list(contexts)
            suffix, after_suffix = [event["suffix"] for event in checks_workload["events"] if event["turn"]][:2]
            checks = {}
            original_waits = controller.mean_waits
            try:
                for policy in ("fixed_ttl", "mean_duration"):
                    if not engine.reset_prefix_cache():
                        raise RuntimeError("Functional check cold reset refused")
                    if tier is not None:
                        tier.clear()
                    if policy == "mean_duration":
                        contexts = {key: dict(context, tool_type="fast" if i == 0 else "slow")
                                    for i, (key, context) in enumerate(contexts.items())}
                        controller.mean_waits = {"pooled_s": 10, "by_tool_s": {"fast": 1, "slow": 20}}
                    logical_time = 0.0
                    controller.reset(policy, contexts)
                    a = keys[0]
                    prime = request(contexts[a]["tokens"], f"check-{policy}-prime", a, True)
                    if prime["total_cached_tokens"]:
                        raise RuntimeError("Unexpected functional primer hit")
                    if policy == "fixed_ttl":
                        logical_time = args.fixed_ttl / 2
                        before = request(contexts[a]["tokens"] + suffix, "check-ttl-before", a, False)
                        logical_time += args.fixed_ttl + 1
                        after = request(contexts[a]["tokens"] + after_suffix, "check-ttl-after", a, False)
                        n = len(contexts[a]["tokens"])
                        if (before["gpu_hit_tokens"] != n or after["gpu_hit_tokens"] != 0
                                or after["cpu_restore_tokens"] != n or after["ttl_expired_blocks"] != n // 16):
                            raise RuntimeError("Fixed TTL did not produce the expected GPU and CPU hits")
                        checks[policy] = dict(before=before, after=after)
                    else:
                        for i, key in enumerate(keys[1:], 1):
                            logical_time = i
                            request(contexts[key]["tokens"], f"check-mean-prime-{i}", key, True)
                        victims = [b["context"] for r in controller.records for b in r["selected"]
                                   if b["cached"] and b["context"] is not None]
                        if not victims or set(victims) != {keys[1]}:
                            raise RuntimeError(f"Mean duration selected unexpected victims: {set(victims)}")
                        logical_time += 1
                        hit = request(contexts[a]["tokens"] + suffix, "check-mean-fast-return", a, False)
                        logical_time += 1
                        restored = request(contexts[keys[1]]["tokens"] + suffix, "check-mean-slow-return", keys[1], False)
                        if hit["gpu_hit_tokens"] != len(contexts[a]["tokens"]) or not restored["cpu_restore_tokens"]:
                            raise RuntimeError("Mean duration did not produce expected recovery paths")
                        checks[policy] = dict(victim_blocks=len(victims), fast=hit, slow=restored)
            finally:
                controller.mean_waits = original_waits
            write_json(args.output / "functional-checks.json", dict(passed=True, checks=checks))
            print("FUNCTIONAL_CHECKS_PASSED", flush=True)

        for stage, selected in (("warmup", workloads[:1]), ("measurement", workloads)):
            print(f"STAGE_BEGIN {stage}", flush=True)
            for workload, pair_round, arms in replay_pairs(selected, policies, args.arm_order, stage):
                for policy in arms:
                    if not engine.reset_prefix_cache():
                        raise RuntimeError("Cold reset refused")
                    if tier is not None:
                        tier.clear()
                    logical_time = 0.0
                    controller.reset(policy, workload["contexts"])
                    oracle_returns = next_return_times(workload["events"]) if policy in ORACLE_POLICIES else None
                    trial = dict(stage=stage, seed=workload["seed"], scenario=workload["mix"], policy=policy,
                                 pair_round=pair_round, first_policy=arms[0])
                    started = time.perf_counter()
                    samples = []
                    for position, event in enumerate(workload["events"]):
                        logical_time = event["order_time_s"]
                        key, turn = event["context"], event["turn"]
                        context = workload["contexts"][key]
                        tokens = context["tokens"] + (event["suffix"] if turn else [])
                        label = f"{stage}-{workload['seed']}-{workload['mix']}-{pair_round}-{policy}-{position}"
                        if "tool_type_after" in event:
                            controller.contexts[key]["tool_type_after"] = event["tool_type_after"]
                        idle_since = controller.contexts[key]["idle_since"]
                        if turn and idle_since is not None:
                            # The session's previous completed gap: observable when it returns.
                            controller.contexts[key]["last_gap_s"] = logical_time - idle_since
                        if oracle_returns is not None:
                            controller.contexts[key]["oracle_next_return_s"] = oracle_returns[position]
                            controller.contexts[key]["oracle_noise_u"] = noise_draw(workload["seed"], key, position)
                        result = request(tokens, label, key, turn == 0)
                        if result["preemptions"] != 0:
                            raise RuntimeError("Active preemption invalidates the serial workload")
                        if turn == 0 and result["total_cached_tokens"] != 0:
                            raise RuntimeError("Cold independent prefix unexpectedly hit")
                        if turn and cpu_enabled and result["total_cached_tokens"] != len(context["tokens"]):
                            raise RuntimeError("Confirmed CPU copy did not cover returning prefix")
                        # Without a CPU tier, any prefix tokens missing from GPU are recomputed.
                        if turn and not cpu_enabled and result["total_cached_tokens"] > len(context["tokens"]):
                            raise RuntimeError("GPU hits exceeded the returning prefix")
                        result.update(**trial, context=key, turn=turn, role="prime" if turn == 0 else "return",
                                      prefix_tokens=len(context["tokens"]), sequence=position,
                                      synthetic_order_time_s=event["order_time_s"])
                        samples.append(result)
                        rows.append(result)
                        # Persist every completed request without repeatedly rewriting allocation telemetry.
                        with (args.output / "requests.csv").open("a") as stream:
                            writer = csv.DictWriter(stream, fieldnames=list(result))
                            if len(rows) == 1:
                                writer.writeheader()
                            writer.writerow(result)
                        if position % 12 == 11:
                            print(f"PROGRESS {stage} seed={workload['seed']} {workload['mix']} {policy} {position+1}/{len(workload['events'])}", flush=True)
                    trial.update(wall_ms=(time.perf_counter()-started)*1000,
                                 residency=controller.residency(), allocations=list(controller.records))
                    trial_records.append(trial)
                    write_json(args.output / "trials.json", trial_records)
                    returns = [r for r in samples if r["role"] == "return"]
                    print(f"DONE {stage} seed={workload['seed']} {workload['mix']} round={pair_round} {policy}: mean return TTFT={statistics.mean(r['ttft_ms'] for r in returns):.2f}ms", flush=True)
        measurement_replays = len(workloads) * len(policies) * config["measurement_pairs_per_workload"]
        expected = sum(len(w["events"]) for w in workloads) * len(policies) * config["measurement_pairs_per_workload"]
        if sum(r["stage"] == "measurement" for r in rows) != expected:
            raise RuntimeError("Incomplete workload")
        summary = dict(passed=True, completed_requests=len(rows), measurement_requests=expected,
                       excluded_warmup_requests=len(rows)-expected, measurement_replays=measurement_replays,
                       checks=("cold primes; exact GPU+CPU prefix accounting; CPU server restore logs; 32 generated tokens; zero preemptions"
                               if cpu_enabled else "cold primes; GPU hits within prefix, rest recomputed; 32 generated tokens; zero preemptions"))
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


def make_workload(source, seed, mix):
    """Freeze synthetic arrival ordering independently of policy outcomes."""
    bank = sorted({t for prompt in source["prompts"].values() for t in prompt})
    rng = random.Random(seed)
    lengths = [4096]*16 if mix == "uniform" else [512, 1024, 2048, 4096]*4
    # Separate streams keep ordering and tool assignments identical across mixes.
    random.Random(seed + 1000).shuffle(lengths)
    tools = ["*Search"]*8 + ["*Wait/Poll"]*8
    rng.shuffle(tools)
    contexts = {f"s{i:02d}": dict(tokens=synthetic_tokens(f"session:{i}", lengths[i], seed, bank), tool_type=tools[i]) for i in range(16)}
    events = [dict(context=key, turn=0, suffix=[], order_time_s=0.) for key in contexts]
    queue = []
    for i, key in enumerate(contexts):
        # Controlled correlation with tool category; not measured tool execution.
        scale = 2. if tools[i] == "*Search" else 20.
        heapq.heappush(queue, (rng.lognormvariate(math.log(scale), 1.), key, 1))
    while queue:
        when, key, turn = heapq.heappop(queue)
        events.append(dict(context=key, turn=turn, order_time_s=when,
                           suffix=synthetic_tokens(f"suffix:{key}:{turn}", 16, seed, bank)))
        if turn == 1:
            scale = 2. if contexts[key]["tool_type"] == "*Search" else 20.
            heapq.heappush(queue, (when+rng.lognormvariate(math.log(scale), 1.), key, 2))
    return dict(seed=seed, mix=mix, contexts=contexts, events=events)


def noise_draw(seed, key, position):
    """Uniform in [0, 1), fixed by request identity so both policy orders flip the same labels."""
    digest = hashlib.sha256(f"{seed}-{key}-{position}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def next_return_times(events):
    """For each ordered request, find the next request in its own session."""
    following = {}
    result = [None] * len(events)
    for index in range(len(events) - 1, -1, -1):
        event = events[index]
        key = event["context"]
        result[index] = following.get(key)
        following[key] = event["order_time_s"]
    return result


def replay_pairs(workloads, policies, order, stage):
    for index, workload in enumerate(workloads):
        forward = tuple(policies)
        if order == "counterbalanced":
            if len(forward) == 2:
                first = forward if index % 2 == 0 else forward[::-1]
            else:
                rotation = index % len(forward)
                first = forward[rotation:] + forward[:rotation]
            yield workload, 0, first
            if stage == "measurement":
                yield workload, 1, first[::-1]
        elif order == "listed":
            yield workload, 0, forward
        elif len(policies) == 2:
            yield workload, 0, forward if index % 2 == 0 else forward[::-1]
        else:
            seed_index = next(i for i, seed in enumerate(dict.fromkeys(w["seed"] for w in workloads))
                              if seed == workload["seed"])
            rotation = (seed_index + (workload["mix"] == "mixed")) % len(policies)
            yield workload, 0, forward[rotation:] + forward[:rotation]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PROJECT_ROOT / "runs/plans/native-lru-probe-v2.json")
    parser.add_argument("--return-model", type=Path, default=PROJECT_ROOT / "runs/live-policy/four-logical-02/fitted-return-model.json")
    parser.add_argument("--costs", type=Path, default=PROJECT_ROOT / "experiments/recovery_cost_profile/results.json")
    parser.add_argument("--model-from", type=Path,
                        help="Plan whose model fields replace those of --plan; its token IDs must match")
    parser.add_argument("--gpu-bytes", type=int, default=256 * 2**20)
    parser.add_argument("--cpu-cache", choices=("lmcache", "none"), default="lmcache",
                        help="none disables the CPU tier, so evicted prefixes are recomputed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    parser.add_argument("--mixes", nargs="+", choices=("uniform", "mixed"), default=["uniform", "mixed"])
    parser.add_argument("--arm-order", choices=("rotate", "listed", "counterbalanced"), default="rotate")
    parser.add_argument("--policies", nargs="+", choices=("lru", "statevalue", "statevalue_no_size",
                        "statevalue_fixed_probability", TAIL_FIX_POLICY, FULL_PREFIX_POLICY, SCORING_ONLY_POLICY,
                        MARGINAL_POLICY, *ORACLE_POLICIES, *SEQUENCE_POLICIES, *LIVE_BASELINE_POLICIES),
                        default=["lru", "statevalue"])
    parser.add_argument("--reference-policy", choices=("lru", "statevalue"), default="lru")
    parser.add_argument("--fixed-ttl", type=float, default=10, help="Idle GPU expiration window in seconds")
    parser.add_argument("--marginal-window-blocks", type=int, default=MARGINAL_WINDOW_BLOCKS,
                        help="Blocks considered on each side of the native LRU allocation boundary")
    parser.add_argument("--marginal-min-saving-ms", type=float, default=MARGINAL_MIN_SAVING_MS,
                        help="Minimum estimated saving for a marginal-cost exchange")
    parser.add_argument("--marginal-audit", action="store_true",
                        help="Log candidate rejection counts and counterfactual choices without applying them")
    parser.add_argument("--duration-trace", type=Path, nargs="+", help="Calibration trace for mean_duration")
    parser.add_argument("--mean-waits-from", type=Path, help="Reuse fitted mean waits from a prior run config")
    parser.add_argument("--adaptive-ttl-trace", type=Path, nargs="+",
                        help="Calibration trace for per-tool adaptive TTLs; a held-out replay must use its calibration file")
    parser.add_argument("--adaptive-ttl-quantile", type=float,
                        help="Per-tool gap quantile for adaptive TTL; default matches the fixed TTL's calibration coverage")
    parser.add_argument("--calibration-trace", type=Path, nargs="+",
                        help="Refit StateValue and mean durations on these calibration inputs")
    parser.add_argument("--heldout-trace", type=Path, help="Held-out FreeInference session file")
    parser.add_argument("--frozen-workload-from", type=Path,
                        help="Reuse validated cohorts from a prior held-out replay directory")
    parser.add_argument("--calibration-exclude", type=Path, help="Calibration source file for session overlap exclusion")
    parser.add_argument("--evaluation-exclude", type=Path, nargs="+", default=(),
                        help="Prior evaluation source files whose session IDs should be excluded")
    parser.add_argument("--policy-clock", choices=("logical", "wall"), default="wall")
    parser.add_argument("--steps-per-session", type=int, default=3,
                        help="Held-out requests replayed per session: 3 (original design), more, or 0 for the whole tool chain")
    parser.add_argument("--functional-checks", action="store_true")
    parser.add_argument("--recovery-sweep", action="store_true")
    parser.add_argument("--sweep-repeats", type=int, default=14)
    parser.add_argument("--sweep-warmups", type=int, default=2)
    args = parser.parse_args()
    if args.recovery_sweep and (args.sweep_repeats < 1 or args.sweep_warmups < 0
                                or args.heldout_trace or args.functional_checks):
        parser.error("Recovery sweep requires positive measurement rounds and no other workload mode")
    if (len(set(args.policies)) != len(args.policies) or len(args.policies) < 2
            or not {"statevalue", args.reference_policy} <= set(args.policies)):
        parser.error("Choose at least two unique policies including StateValue and the reference")
    if SCORING_ONLY_POLICY in args.policies and "lru" not in args.policies:
        parser.error("The scoring-only control requires a native LRU arm")
    if set(ORACLE_POLICIES) & set(args.policies) and not args.heldout_trace:
        parser.error("The return oracle requires a held-out logical trace replay")
    if args.frozen_workload_from and not args.heldout_trace:
        parser.error("Frozen workloads require the original held-out trace inputs")
    if args.steps_per_session != 3 and (not args.heldout_trace or args.frozen_workload_from):
        parser.error("Other session lengths need a fresh held-out trace replay")
    if args.steps_per_session not in (0, 3) and args.steps_per_session < 3:
        parser.error("Replay at least three requests per session, or 0 for the whole chain")
    if set(SEQUENCE_POLICIES) & set(args.policies) and not (args.heldout_trace and args.calibration_exclude):
        parser.error("The sequence policy is fitted on --calibration-exclude in a held-out replay")
    if args.marginal_window_blocks < 1:
        parser.error("The marginal window must contain at least one block per side")
    if args.marginal_audit and MARGINAL_POLICY not in args.policies:
        parser.error("The marginal audit requires a marginal-cost arm")
    if args.heldout_trace and (args.policy_clock != "logical" or not args.calibration_exclude
                              or args.calibration_trace or args.duration_trace or args.functional_checks):
        parser.error("Held-out replay requires a logical clock, frozen model, and --calibration-exclude")
    if args.heldout_trace and args.heldout_trace.resolve() == args.calibration_exclude.resolve():
        parser.error("Use separate held-out and calibration files")
    if len(set(args.mixes)) != len(args.mixes):
        parser.error("Choose unique workload mixes")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose unique workload seeds")
    if "mean_duration" in args.policies and not (args.duration_trace or args.calibration_trace or args.mean_waits_from):
        parser.error("Supply a calibration source or --mean-waits-from for mean_duration")
    if ADAPTIVE_TTL_POLICY in args.policies:
        if not (args.adaptive_ttl_trace or args.duration_trace or args.calibration_trace):
            parser.error("Supply --adaptive-ttl-trace or a calibration trace for adaptive_ttl")
        if args.heldout_trace and (not args.adaptive_ttl_trace or not args.calibration_exclude or
                                   {p.resolve() for p in args.adaptive_ttl_trace} != {args.calibration_exclude.resolve()}):
            parser.error("Held-out adaptive TTL must be fitted on the --calibration-exclude file only")
        if args.adaptive_ttl_quantile is not None and not 0 < args.adaptive_ttl_quantile < 1:
            parser.error("The adaptive TTL quantile must lie strictly between 0 and 1")
    elif args.adaptive_ttl_trace or args.adaptive_ttl_quantile is not None:
        parser.error("Adaptive TTL options require the adaptive_ttl policy")
    if sum(bool(option) for option in (args.duration_trace, args.calibration_trace, args.mean_waits_from)) > 1:
        parser.error("Use one calibration input option")
    if args.functional_checks and (args.policy_clock != "logical" or args.fixed_ttl <= 0
                                   or args.gpu_bytes != 256 * 2**20):
        parser.error("Functional checks require a logical clock, positive TTL, and 256 MiB GPU KV")
    try:
        nonnegative(args.fixed_ttl, "fixed_ttl")
        nonnegative(args.marginal_min_saving_ms, "marginal minimum saving")
    except ValueError as exc:
        parser.error(str(exc))
    args.repeats, args.warmups = len(args.seeds), 1
    (PROJECT_ROOT / ".cache").mkdir(exist_ok=True)
    # One live run per GPU allocation: Slurm keeps GPUs exclusive across jobs, so the lock is per job
    # (per host outside Slurm), and jobs sharing the home file system may run in parallel.
    scope = f"{socket.gethostname()}-{os.environ.get('SLURM_JOB_ID', 'local')}"
    with (PROJECT_ROOT / f".cache/live-policy-{scope}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)

if __name__ == "__main__":
    main()
