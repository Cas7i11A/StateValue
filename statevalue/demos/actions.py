"""Run and verify global retain/offload/discard on owned single-prefix services."""
import argparse
import fcntl
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

from statevalue.baselines.runner import ROOT, Services, delta, port_busy, retrieved_tokens, utc, write_json
from statevalue.baselines.workload import load_workload
from statevalue.cache.actions import CacheActions, assess, metrics_snapshot
from statevalue.workloads.replay import stream_request
from statevalue.workloads.trace import file_sha256
from statevalue.paths import runtime_sources, snapshot_sources


def probe_inputs(plan):
    if plan["kind"] != "pressure_probe" or len(plan["sessions"]) != 1:
        raise ValueError("Action demo requires a single-session frozen pressure probe")
    steps = plan["sessions"][0]["steps"]
    prime = plan["prompts"][steps[0]["prompt_ref"]]
    query = plan["prompts"][steps[-1]["prompt_ref"]]
    if (steps[0]["label"] != "A_first" or steps[-1]["label"] != "A_repeat"
            or len(prime) % 16 or query[:len(prime)] != prime or len(query) != len(prime) + 16):
        raise ValueError("Expected identical full-chunk A prefix plus a 16-token query suffix")
    return prime, query


def trial_schedule(actions, repeats, lengths, warmup_repeats=0):
    """Warm every condition, then rotate length and path order across rounds."""
    schedule = []
    for stage, count in (("warmup", warmup_repeats), ("measurement", repeats)):
        for repeat in range(count):
            ordered_lengths = lengths[repeat % len(lengths):] + lengths[:repeat % len(lengths)]
            for length in ordered_lengths:
                offset = (repeat + lengths.index(length)) % len(actions)
                for action in actions[offset:] + actions[:offset]:
                    schedule.append(dict(stage=stage, repeat=repeat + 1, prefix_tokens=length, action=action))
    return schedule


def run(args, plan, prime, query):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "services").mkdir()
    (out / "source").mkdir()
    sources = runtime_sources()
    snapshot_sources(out / "source", sources)
    shutil.copyfile(args.plan, out / "workload.json")
    lengths = args.prefix_lengths if args.profile else [len(prime)]
    schedule = trial_schedule(args.actions, args.repeats, lengths, args.warmup_repeats if args.profile else 0)
    inputs = {str(length): {"prime": prime[:length], "query": prime[:length] + query[len(prime):]} for length in lengths}
    write_json(out / "profile-inputs.json", inputs)
    config = {"kind": "recovery_cost_profile" if args.profile else "three_action_functional_demo", "scope": "global_isolated_single_prefix",
              "actions": args.actions, "repeats": args.repeats, "gpu_kv_bytes": args.gpu_kv_bytes,
              "model": plan["model"], "seed": plan["seed"], "output_tokens": 32,
              "prefix_tokens": len(prime), "query_tokens": len(query),
              "prefix_lengths": lengths, "warmup_repeats": args.warmup_repeats if args.profile else 0,
              "trial_schedule": schedule, "profile_inputs_sha256": file_sha256(out / "profile-inputs.json"),
              "timing_definition": "HTTP request start to first nonempty streamed text; full latency through SSE completion",
              "timing_excludes": ["priming", "cache control/reset", "quiescence checks", "service startup"],
              "workload_sha256": file_sha256(args.plan), "started": utc(),
              "versions": {n: version(n) for n in ("torch", "vllm", "lmcache", "flashinfer-python")},
              "source_sha256": {n: file_sha256(ROOT / n) for n in sources},
              "limitations": ["global invalidation, not per-session control", "retain does not pin under pressure",
                              "offload reuses a previously stored CPU copy", "GPU reset does not deallocate CUDA memory",
                              "no other clients or active requests allowed", "CPU-only LMCache; no L2 tiers"]}
    write_json(out / "config.json", config)

    def emit(event, **fields):
        with (out / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(utc=utc(), event=event, **fields)) + "\n")

    services = Services(out, args.gpu_kv_bytes, plan["model"]["revision"], "lmcache",
                        extra_env={"VLLM_SERVER_DEV_MODE": "1"})
    control = CacheActions(services, emit, args.wait_timeout)
    summary = {"passed": False, "trials": [], "scope": config["scope"]}
    measurement_log_offset = None

    def request(tokens, label):
        raw, before = metrics_snapshot()
        (out / f"{label}-before.prom").write_text(raw)
        offset = services.log("lmcache").stat().st_size
        emit("request_begin", label=label, prompt_tokens=len(tokens))
        result = stream_request("http://127.0.0.1:8000", plan["model"]["name"], [], 32, 120,
                                prompt_token_ids=tokens, seed=plan["seed"], fixed_output=True)
        control.wait_idle()
        raw, after = metrics_snapshot()
        (out / f"{label}-after.prom").write_text(raw)
        with services.log("lmcache").open("rb") as stream:
            stream.seek(offset)
            log = stream.read().decode(errors="replace")
        (out / f"{label}-cpu.log").write_text(log)
        usage = result["usage"]
        measured = {"prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "gpu_hit_tokens": delta(before, after, "vllm:prefix_cache_hits_total"),
                    "cpu_hit_tokens": delta(before, after, "vllm:external_prefix_cache_hits_total"),
                    "prefill_tokens": delta(before, after, "vllm:request_prefill_kv_computed_tokens_sum"),
                    "preemptions": delta(before, after, "vllm:num_preemptions_total"),
                    "retrieved_tokens": retrieved_tokens(log)}
        emit("request_complete", label=label, measured=measured, result=result)
        if usage.get("prompt_tokens") != len(tokens) or usage.get("completion_tokens") != 32:
            raise RuntimeError("Request does not match frozen token counts")
        return result, measured, offset

    try:
        print(f"Starting owned services. Output: {out}", flush=True)
        services.launch("lmcache")
        services.wait_ready("lmcache")
        services.launch("vllm")
        services.wait_ready("vllm")
        control.wait_idle()
        for item in schedule:
            stage, repeat, length, action = (item[k] for k in ("stage", "repeat", "prefix_tokens", "action"))
            trial_prime, trial_query = inputs[str(length)]["prime"], inputs[str(length)]["query"]
            label = f"{stage}-n{length}-r{repeat}-{action}" if args.profile else f"r{repeat}-{action}"
            if stage == "measurement" and measurement_log_offset is None:
                measurement_log_offset = services.log("vllm").stat().st_size
                emit("measurement_stage_begin", vllm_log_offset=measurement_log_offset)
            emit("trial_begin", label=label)
            control.cold()
            _, prime_metrics, offset = request(trial_prime, label + "-prime")
            if (prime_metrics["gpu_hit_tokens"] != 0 or prime_metrics["cpu_hit_tokens"] != 0
                    or prime_metrics["prefill_tokens"] != length):
                raise RuntimeError("Priming did not start from a cold cache")
            # Completion logs are evidence of finished storage, not just issued stores.
            deadline = time.monotonic() + args.wait_timeout
            stored = 0
            while time.monotonic() < deadline:
                with services.log("lmcache").open("rb") as stream:
                    stream.seek(offset)
                    stored = sum(map(int, re.findall(r"Stored\s+(\d+)\s+tokens", stream.read().decode(errors="replace"))))
                if stored >= length:
                    break
                time.sleep(.2)
            if stored < length:
                raise RuntimeError("CPU storage of full prefix not confirmed")
            emit("cpu_copy_confirmed", label=label, stored_tokens=stored)
            receipt = control.apply(action, length)
            result, measured, _ = request(trial_query, label + "-reuse")
            acceptance = assess(action, measured, length, len(trial_query))
            row = dict(label=label, action=action, repeat=repeat, stage=stage, prefix_tokens=length,
                       stored_tokens=stored, receipt=receipt, measured=measured,
                       ttft_s=result["ttft_s"], latency_s=result["request_latency_s"],
                       acceptance=acceptance)
            summary["trials"].append(row)
            emit("trial_complete", **row)
            write_json(out / "summary.json", summary)
            print(f"{label}: {'PASS' if acceptance['passed'] else 'FAIL'} {measured}", flush=True)
            if not acceptance["passed"]:
                raise RuntimeError(f"{label}: action path acceptance failed")
        if measurement_log_offset is not None:
            with services.log("vllm").open("rb") as stream:
                stream.seek(measurement_log_offset)
                warnings = [line for line in stream.read().decode(errors="replace").splitlines()
                            if "JIT compilation during inference" in line]
            summary["measurement_jit_warnings"] = warnings
        summary["measurement_trials"] = sum(t["stage"] == "measurement" for t in summary["trials"])
        summary["warmup_trials"] = sum(t["stage"] == "warmup" for t in summary["trials"])
        summary["passed"] = True
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        (out / "error.txt").write_text(traceback.format_exc())
        emit("run_failed", error=summary["error"])
        print(summary["error"], file=sys.stderr, flush=True)
    finally:
        try:
            services.close()
        except Exception as exc:
            summary.update(passed=False, cleanup_error=f"{type(exc).__name__}: {exc}")
        summary["finished"] = utc()
        write_json(out / "summary.json", summary)
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "runs/plans/native-lru-probe-v2.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actions", nargs="+", choices=("retain", "offload", "discard"), default=["retain", "offload", "discard"])
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--profile", action="store_true", help="Profile several prefix lengths after excluded warmup trials")
    parser.add_argument("--prefix-lengths", nargs="+", type=int, default=[512, 1024, 2048, 4096])
    parser.add_argument("--warmup-repeats", type=int, default=2)
    parser.add_argument("--gpu-kv-bytes", type=int, default=268435456)
    parser.add_argument("--wait-timeout", type=float, default=60)
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 10 if args.profile else 2
    if args.repeats < 1 or args.gpu_kv_bytes < 1 or not math.isfinite(args.wait_timeout) or args.wait_timeout <= 0:
        parser.error("Require positive repeats, GPU KV bytes and finite wait timeout")
    plan = load_workload(args.plan)
    prime, query = probe_inputs(plan)
    if args.profile and (args.warmup_repeats < 1 or not args.prefix_lengths or len(set(args.prefix_lengths)) != len(args.prefix_lengths)
            or any(length <= 0 or length % 16 or length > len(prime) for length in args.prefix_lengths)):
        parser.error("Require positive warmup repeats and unique full-chunk lengths within the frozen A prefix")
    if len(set(args.actions)) != len(args.actions):
        parser.error("Actions must be unique")
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    # Cooperating demos are serialized; refuse to attach to any existing service.
    (ROOT / ".cache").mkdir(exist_ok=True)
    with (ROOT / ".cache/action-demo.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another action demo is running")
        if any(port_busy(port) for port in (5555, 8000, 8080)):
            parser.error("Ports 5555/8000/8080 must be unused; this demo starts its own services")
        return run(args, plan, prime, query)


if __name__ == "__main__":
    raise SystemExit(main())
