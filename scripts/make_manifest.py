"""Write manifest.json: what every reported result was run with.

The manifest is generated, not hand-written: per-experiment fields are read from the results.json
files the runners wrote, and every file is listed with its SHA-256, so a reader can check that the
numbers in the paper come from the committed reports. Run from the repository root:

    python scripts/make_manifest.py            # rewrites manifest.json
    python scripts/make_manifest.py --check    # fails if manifest.json is out of date
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manifest.json"
LIVE_KEYS = ("kind", "policies", "reference_policy", "cpu_cache_mode", "cpu_budget_bytes", "gpu_kv_bytes",
             "actual_blocks", "usable_gpu_capacity_tokens", "output_tokens", "dtype", "seed", "workload_seeds",
             "repeats", "excluded_warmup_rounds", "measurement_pairs_per_workload", "sessions_per_workload",
             "requests_per_session", "arm_order", "policy_clock", "inference_mode", "gpu", "torch",
             "workload_sha256")
PROFILE_KEYS = ("kind", "gpu_kv_bytes", "actual_gpu_capacity_tokens", "cpu_cache_bytes", "samples_per_condition",
                "warmups_per_condition", "versions", "started", "finished", "profile_inputs_sha256")
SCREEN_KEYS = ("split", "chains", "gpu_mib", "set", "day")

# Facts that no result file records; they match the paper's methodology and resource tables.
STATIC = {
    "project": "StateValue: value-based KV retention across agent tool gaps (COMS 6998, Columbia, Fall 2026)",
    "machines": {
        "cluster": "Columbia Insomnia, Slurm (account edu; partitions burst for GPU jobs, short for CPU jobs)",
        "gpu_jobs": "one NVIDIA RTX A6000 (48 GB), 4 CPU cores, 24 GB RAM; 12 cores for the CPU-tier stall check",
        "cpu_jobs": "block replays and model fits on CPU nodes, 1-12 cores",
        "os": "Red Hat Enterprise Linux 9.3, CUDA 12.9 at /usr/local/cuda-12.9",
    },
    "software": {
        "python": "3.12.16 (uv venv)",
        "pinned": {"vllm": "0.30.0+cu129", "torch": "2.13.0+cu129", "flashinfer-python": "0.6.18.post1",
                   "numpy": "2.2.6", "zstandard": "0.25.0",
                   "lmcache": "0.5.5 built from tag v0.5.5, commit 05a013b29da78cf2321b9b46ec5039dde2fb0bb0"},
        "requirements": "environment/requirements-cu129.txt",
        "lock_file": "environment/requirements-cu129-working.txt",
        "figures": "matplotlib (any recent version; installed into a throwaway venv by the job scripts)",
    },
    "models": {
        "Qwen/Qwen2.5-1.5B-Instruct": {"revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "dtype": "float16",
                                       "weights_sha256": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
                                       "fetch": "python environment/fetch_model.py"},
        "Qwen/Qwen2.5-14B-Instruct": {"revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8", "dtype": "float16",
                                      "use": "recovery-cost profile only"},
    },
    "data": {
        "trace": "harvardMadsys/freeinference_agentic_trace (Hugging Face dataset, CC-BY-4.0), "
                 "release/2026-08-30_2026-09-05",
        "calibration_day": "2026-08-30",
        "splits": {"dev": "Sep 1-3 and Sep 4 cohorts 45+ (58 cohorts, 17,926 returns)",
                   "held_out": "Sep 4-5 cohorts 42-44 (6 cohorts; the live test)",
                   "fresh": "Sep 5 cohorts 45+ (12 cohorts, 4,384 returns)"},
        "cohort": "16 sessions picked by a hash of their IDs; seeds 42, 43, 44 are the live cohorts",
        "sample": "data/freeinference/2026-05-17.jsonl.zst (wait-gap analysis)",
    },
    "seeds": {
        "workload_seeds": [42, 43, 44],
        "engine_seed": 42,
        "bootstrap": "5,000 draws, random.Random(0), sessions resampled (central_result.py, figures)",
        "decoding": "greedy, exactly 32 output tokens",
    },
    "resource_budgets": {
        "gpu_hours": {"whole_chain_test": 5.3, "ttl_baselines": 1.6, "recompute_runs": 0.8, "14b_profile": 0.4,
                      "total_including_development_and_failed_jobs": 48},
        "cpu_core_hours": 5.8,
        "wall_clock": {"whole_chain_test_h": 5.2, "ttl_baseline_run_h": 0.4, "last_screen_batch_min": 2.2},
        "api_calls": "none; all inference runs locally on vLLM",
        "project_period": "2026-10-28 to 2026-12-20",
    },
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return str(path.relative_to(ROOT))


def experiment(path):
    data = json.loads(path.read_text())
    config = data.get("config")
    if config:  # live interleaved runs
        entry = {k: config[k] for k in LIVE_KEYS if k in config}
        entry["model"] = {k: config["model"][k] for k in ("name", "revision", "dtype")}
        inputs = config.get("inputs", {})
        entry["inputs_sha256"] = inputs if isinstance(inputs, dict) else str(inputs)
        if "sequence_model" in config:
            seq = config["sequence_model"]
            entry["sequence_model"] = {k: seq[k] for k in ("fitted_on", "forms", "k") if k in seq}
        entry["validation"] = data.get("validation")
    elif data.get("kind") == "recovery_cost_profile":
        entry = {k: data[k] for k in PROFILE_KEYS if k in data}
        entry["model"] = {k: data["model"][k] for k in ("name", "revision", "dtype")}
    else:
        entry = {k: data[k] for k in ("kind", "source_dataset", "sources", "bootstrap") if k in data}
    entry["analysis_source_sha256"] = data.get("analysis_source_sha256")
    return entry


def build():
    manifest = dict(STATIC)
    manifest["environment_files"] = {rel(p): sha256(p) for p in sorted((ROOT / "environment").glob("*.txt"))}
    manifest["fixed_inputs"] = {rel(p): sha256(p) for p in (
        ROOT / "runs/plans/native-lru-probe-v2.json",
        ROOT / "runs/live-policy/four-logical-02/fitted-return-model.json",
        ROOT / "experiments/recovery_cost_profile/results.json",
        ROOT / "experiments/recovery_cost_profile_larger/qwen2.5-14b/results.json")}
    manifest["live_and_profile_results"] = {
        rel(p.parent): dict(experiment(p), results_sha256=sha256(p))
        for p in sorted((ROOT / "experiments").rglob("results.json"))
        if "policy_iteration" not in p.parts}
    screens = {}
    for p in sorted((ROOT / "experiments/policy_iteration/results").rglob("*.json")):
        data = json.loads(p.read_text())
        entry = {k: data.get(k) for k in SCREEN_KEYS}
        if "costs" in data:
            entry["costs"] = Path(data["costs"]).name
        entry["rows"] = len(data["rows"])
        entry["sha256"] = sha256(p)
        screens[rel(p)] = entry
    manifest["block_replay_results"] = {
        "command": "python -m experiments.policy_iteration.screen OUT.json SPLIT --chains [options] "
                   "(see experiments/policy_iteration/README.md); deterministic, no seeds beyond the cohorts",
        "files": screens}
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = json.dumps(build(), indent=1, sort_keys=False) + "\n"
    if args.check:
        ok = OUT.exists() and OUT.read_text() == text
        print("manifest.json is", "up to date" if ok else "OUT OF DATE (run python scripts/make_manifest.py)")
        sys.exit(0 if ok else 1)
    OUT.write_text(text)
    print(f"Wrote {rel(OUT)}")


if __name__ == "__main__":
    main()
