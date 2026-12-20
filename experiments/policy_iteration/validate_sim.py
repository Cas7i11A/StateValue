"""Check the block replay against live raw runs, allocation by allocation.

Usage: python -m experiments.policy_iteration.validate_sim RUN_DIR [RUN_DIR ...]
Each RUN_DIR holds config.json, workloads.json, trials.json and requests.csv
from a live_policy_interleaved run.
"""
import csv
import json
import sys
from pathlib import Path

from statevalue.cache.live_priority import SEQUENCE_POLICIES
from statevalue.policies.sequence_model import SequenceModel, sequences
from statevalue.policies.statevalue import RecoveryCosts
from statevalue.simulation.block_policies import live_scorer, oracle_hook
from statevalue.simulation.blocks import replay

ROOT = Path(__file__).resolve().parents[2]


def load_inputs(run):
    config = json.loads((run / "config.json").read_text())
    model_path = next(p for p in config["inputs"] if p.endswith("fitted-return-model.json") or "return_model" in p)
    costs_path = next(p for p in config["inputs"] if "recovery_cost_profile" in p and p.endswith("results.json"))
    model = json.loads((ROOT / model_path).read_text())
    costs = RecoveryCosts(json.loads((ROOT / costs_path).read_text()))
    return config, model, costs


def check(run):
    run = Path(run)
    config, model, costs = load_inputs(run)
    workloads = {w["seed"]: w for w in json.loads((run / "workloads.json").read_text())}
    trials = json.loads((run / "trials.json").read_text())
    rows = {}
    for r in csv.DictReader((run / "requests.csv").open()):
        rows.setdefault((r["stage"], r["seed"], r["policy"], r["pair_round"]), []).append(r)
    cpu = config["cpu_cache_mode"] != "none"
    sequence_model = None
    if set(SEQUENCE_POLICIES) & {t["policy"] for t in trials}:
        sequence_model = SequenceModel(sequences([ROOT / config["sequence_model"]["fitted_on"]]))
    summary = []
    for t in trials:
        w = workloads[t["seed"]]
        scorer = live_scorer(t["policy"], model, costs, config.get("mean_waits"), sequence_model)
        results, records = replay(w, scorer, num_blocks=config["actual_blocks"], cpu_tier=cpu,
                                  before_request=oracle_hook(w))
        live_rows = sorted(rows[(t["stage"], str(t["seed"]), t["policy"], str(t["pair_round"]))],
                           key=lambda r: int(r["sequence"]))
        hits = sum(int(r["gpu_hit_tokens"]) == s["gpu_hit_tokens"] for r, s in zip(live_rows, results))
        live_alloc = [(a["count"], [(s["context"], s["cached"]) for s in a["selected"]]) for a in t["allocations"]]
        sim_alloc = [(a["count"], a["selected"]) for a in records]
        same = sum(a == b for a, b in zip(live_alloc, sim_alloc))
        first_bad = next((i for i, (a, b) in enumerate(zip(live_alloc, sim_alloc)) if a != b), None)
        misses = sum(s["turn"] > 0 and s["gpu_hit_tokens"] < s["prefix_tokens"] for s in results)
        summary.append((t["stage"], t["seed"], t["policy"], t["pair_round"], f"{hits}/{len(live_rows)}",
                        f"{same}/{len(live_alloc)}", len(sim_alloc), first_bad, misses))
    return summary


if __name__ == "__main__":
    for run in sys.argv[1:]:
        print("==", run)
        ok = True
        for row in check(run):
            stage, seed, policy, rnd, hits, allocs, n_sim, first_bad, misses = row
            good = first_bad is None and hits.split("/")[0] == hits.split("/")[1]
            ok &= good
            print(f"{'OK ' if good else 'BAD'} {stage:11s} {seed} {policy:28s} r{rnd} hit-tokens {hits:7s} allocations {allocs:7s} "
                  f"(sim {n_sim}) first-diff {first_bad} sim-misses {misses}")
        print("ALL MATCH" if ok else "MISMATCH")
