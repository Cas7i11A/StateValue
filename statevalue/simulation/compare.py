"""Run a frozen session-held-out LRU/StateValue comparison without GPU services."""
import argparse
import json
import math
from pathlib import Path

from statevalue.policies.baselines import BASELINE_POLICIES, fit_mean_waits
from statevalue.paths import PROJECT_ROOT, runtime_sources, snapshot_sources
from statevalue.policies.statevalue import RecoveryCosts, fit, write_json
from statevalue.simulation.engine import Simulator
from statevalue.simulation.report import report, write_csv
from statevalue.simulation.workload import Request, capacity_bounds, prepare
from statevalue.workloads.trace import file_sha256


def compare(args):
    if not args.no_plots:
        import importlib.util
        if importlib.util.find_spec("matplotlib") is None:
            raise ValueError("matplotlib unavailable; use --no-plots, then render with python -m statevalue.simulation.report REPORT in a plotting environment")
    if args.output.exists() or args.report.exists():
        raise ValueError("Output/report exists; choose fresh directories")
    if args.output.resolve() == args.report.resolve():
        raise ValueError("Raw output and compact report must use different directories")
    if "lru" not in args.policies or "statevalue" not in args.policies:
        raise ValueError("Include both lru and statevalue")
    if any(not math.isfinite(x) or x < 0 for x in args.write_rates) or not args.write_rates:
        raise ValueError("Write rates must be finite and nonnegative")
    if any(type(x) is not int or x < 0 for x in args.cpu_mib):
        raise ValueError("CPU capacities must be nonnegative integers")
    if not args.cpu_mib or len(set(args.policies)) != len(args.policies):
        raise ValueError("Require CPU budgets and unique policies")
    if args.gpu_mib and any(type(x) is not int or x <= 0 for x in args.gpu_mib):
        raise ValueError("GPU capacities must be positive integers")
    if not math.isfinite(args.fixed_ttl) or args.fixed_ttl < 0:
        raise ValueError("Fixed TTL must be finite and nonnegative")
    costs = RecoveryCosts(json.loads(args.costs.read_text()))
    workload = prepare(args.inputs, folds=args.folds, split_seed=args.split_seed,
                       layout_seeds=args.layout_seeds, arrival_window_s=args.arrival_window,
                       lengths=tuple(costs.lengths))
    assignment = workload["assignment"]
    scenarios, peak, all_context = {}, 0, 0
    for seed, rows in workload["layouts"].items():
        for fold in range(args.folds):
            requests = [Request(**r) for r in rows if assignment[r["session_id"]] == fold]
            if not requests:
                raise ValueError("A fold has no simulated requests")
            bounds = capacity_bounds(requests, costs.model["kv_bytes_per_token"])
            peak = max(peak, bounds["peak_active_bytes"])
            all_context = max(all_context, bounds["all_context_bytes"])
            scenarios[(int(seed), fold)] = requests
    if args.gpu_mib:
        budgets = sorted(set(n * 2**20 for n in args.gpu_mib))
        if budgets[0] < peak:
            raise ValueError(f"GPU budget below protected active footprint ({peak / 2**20:g} MiB)")
        budgets = sorted(set(budgets + [all_context]))
    else:
        budgets = sorted(set(min(all_context, math.ceil(peak * multiplier / 2**20) * 2**20)
                             for multiplier in (1, 1.25, 1.5, 2)) | {all_context})
    args.output.mkdir(parents=True)
    write_json(args.output / "workload.json", workload)
    models, mean_waits = {}, {}
    split_records = []
    for fold in range(args.folds):
        train = [r for r in workload["training_rows"] if assignment[r["session_id"]] != fold]
        models[fold] = fit(train, horizon_s=args.horizon)
        if "mean_duration" in args.policies:
            mean_waits[fold] = fit_mean_waits(train)
            write_json(args.output / "models" / f"mean-waits-fold-{fold}.json", mean_waits[fold])
        test_ids = sorted(s for s, f in assignment.items() if f == fold)
        train_ids = sorted({r["session_id"] for r in train})
        if set(test_ids) & set(train_ids):
            raise AssertionError("Source-session leakage")
        split_records.append(dict(fold=fold, training_sessions=train_ids, test_sessions=test_ids,
                                  training_gaps=len(train)))
        write_json(args.output / "models" / f"fold-{fold}.json", models[fold])
    names = runtime_sources()
    config = dict(kind="offline_independent_prefix_policy_comparison", schema_version=1,
                  raw_run=str(args.output), folds=args.folds, split_seed=args.split_seed,
                  layout_seeds=args.layout_seeds, arrival_window_s=args.arrival_window,
                  prefix_lengths=costs.lengths, prefix_seed=workload["prefix_seed"],
                  gpu_budgets_bytes=budgets, cpu_budgets_mib=args.cpu_mib,
                  peak_active_bytes=peak, no_eviction_control_bytes=all_context,
                  write_rates_ms_per_mib=args.write_rates, horizon_s=args.horizon,
                  offload_control_ms=args.offload_control_ms, discard_control_ms=args.discard_control_ms,
                  fixed_ttl_s=args.fixed_ttl, policies=args.policies, source_splits=split_records, workload_audit=workload["audit"],
                  sources={str(p): file_sha256(p) for p in [*args.inputs, args.costs]},
                  source_sha256={name: file_sha256(PROJECT_ROOT / name) for name in names})
    write_json(args.output / "config.json", config)
    snapshot_sources(args.output / "source", names)
    results = []
    audit_requests, audit_actions = [], []
    for mode in ("write_through", "on_eviction"):
        rates = [0] if mode == "write_through" else args.write_rates
        for rate in rates:
            for cpu in sorted(set(args.cpu_mib)):
                for gpu in budgets:
                    for (seed, fold), requests in sorted(scenarios.items()):
                        # Preserve full event diagnostics for the tightest budget
                        # and first layout, for both primary and demand scenarios.
                        audit_cpu = min((n for n in args.cpu_mib if n > 0), default=0)
                        audit = gpu == budgets[0] and seed == args.layout_seeds[0] and cpu == audit_cpu
                        for policy in args.policies:
                            simulator = Simulator(costs, models[fold], policy, gpu, cpu * 2**20,
                                                  mode, rate, args.offload_control_ms, args.discard_control_ms, audit,
                                                  ttl_s=args.fixed_ttl, mean_waits=mean_waits.get(fold))
                            result = simulator.run(requests)
                            result.update(layout_seed=seed, fold=fold)
                            results.append(result)
                            if (gpu == all_context and result["counts"].get("gpu_evictions", 0)
                                    != result["counts"].get("ttl_expirations", 0)):
                                raise AssertionError("No-eviction control evicted a GPU prefix")
                            if audit:
                                tags = dict(policy=policy, fold=fold, mode=mode, write_ms_per_mib=rate,
                                            cpu_mib=cpu, gpu_mib=gpu / 2**20, layout_seed=seed)
                                audit_requests.extend(dict(**tags, **r) for r in simulator.requests)
                                audit_actions.extend(dict(**tags, **r) for r in simulator.actions)
                print(f"Completed {mode}, assumed write={rate:g} ms/MiB, CPU={cpu} MiB", flush=True)
    write_json(args.output / "runs.json", results)
    write_csv(args.output / "request_audit.csv", audit_requests)
    write_csv(args.output / "action_audit.csv", audit_actions)
    result = report(config, results, args.report, plots=not args.no_plots)
    print(json.dumps(dict(runs=len(results), report=str(args.report),
                          gpu_mib=[n / 2**20 for n in budgets], folds=args.folds,
                          contexts=workload["audit"]["contexts"])), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--costs", type=Path, default=PROJECT_ROOT / "experiments/recovery_cost_profile/results.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--layout-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--arrival-window", type=float, default=10)
    parser.add_argument("--gpu-mib", type=int, nargs="+")
    parser.add_argument("--cpu-mib", type=int, nargs="+", default=[0, 256, 4096])
    parser.add_argument("--write-rates", type=float, nargs="+", default=[0, .1, 1])
    parser.add_argument("--horizon", type=float, default=10)
    parser.add_argument("--offload-control-ms", type=float, default=0)
    parser.add_argument("--discard-control-ms", type=float, default=0)
    parser.add_argument("--fixed-ttl", type=float, default=10, help="Idle GPU expiration window in seconds")
    parser.add_argument("--policies", choices=["lru", "statevalue", "statevalue_no_history", *BASELINE_POLICIES], nargs="+", default=["lru", "statevalue"])
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    try:
        compare(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
