"""Pool the adaptive TTL runs: paired return-TTFT saving vs. LRU and miss counts per policy.

Fixed before the runs finished. For each day and CPU tier setting, every arm is
compared with LRU on the same matched returns (seed, pair round, sequence). The
95% interval is a request-level bootstrap (5,000 draws, seed 0), as in the poster.

Secondary metrics, added after submission but before any result arrived:
- completion: paired saving in return latency (request through its 32nd output token);
- memory: mean and peak GPU KV held by cached prefixes after each measured request;
- transfer: CPU restore and store tokens, and prefill tokens computed, over measured requests;
- harness requests/s from metrics.csv (serial, one request at a time; not goodput).
Usage: python -m experiments.live_policy_adaptive_ttl.summarize
"""
import csv
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICIES = ("fixed_ttl", "adaptive_ttl", "mean_duration", "statevalue", "statevalue_oracle_no_end")


def miss(row):
    return int(row["gpu_hit_tokens"]) < int(row["prefix_tokens"])


def load(path):
    arms, every = {}, {}
    for r in csv.DictReader(path.open()):
        if r["stage"] != "measurement":
            continue
        every.setdefault(r["policy"], []).append(r)
        if r["role"] == "return":
            arms.setdefault(r["policy"], {})[(r["seed"], r["pair_round"], r["sequence"])] = r
    return arms, every


def paired(ref, alt, field):
    diffs = [float(ref[k][field]) - float(alt[k][field]) for k in ref]
    rng = random.Random(0)
    boot = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
    return statistics.mean(diffs), boot[125], boot[-126]


def resources(rows):
    total = lambda field: sum(int(r[field] or 0) for r in rows)
    return dict(gpu_kv_mean_mib=statistics.mean(int(r["cached_gpu_bytes"]) for r in rows) / 2**20,
                gpu_kv_max_mib=max(int(r["cached_gpu_bytes"]) for r in rows) / 2**20,
                cpu_resident_max_mib=max(int(r["cpu_resident_bytes"] or 0) for r in rows) / 2**20,
                cpu_restore_tokens=total("cpu_restore_tokens"), cpu_store_tokens=total("cpu_store_tokens"),
                computed_prefill_tokens=total("computed_prefill_tokens"),
                ttl_expired_blocks=total("ttl_expired_blocks"))


def summarize(path):
    arms, every = load(path)
    ref = arms["lru"]
    lru_ms = statistics.mean(float(r["ttft_ms"]) for r in ref.values())
    throughput = {r["policy"]: float(r["harness_requests_per_s"])
                  for r in csv.DictReader((path.parent / "metrics.csv").open())}
    out = dict(lru_ms=lru_ms, returns=len(ref), lru_misses=sum(map(miss, ref.values())),
               lru_latency_ms=statistics.mean(float(r["latency_ms"]) for r in ref.values()),
               lru=dict(resources(every["lru"]), harness_requests_per_s=throughput["lru"]), policies={})
    for policy in POLICIES:
        if policy not in arms:
            continue
        alt = arms[policy]
        saved, low, high = paired(ref, alt, "ttft_ms")
        done, done_low, done_high = paired(ref, alt, "latency_ms")
        out["policies"][policy] = dict(
            saved_ms=saved, low_ms=low, high_ms=high, saved_percent=100 * saved / lru_ms,
            completion_saved_ms=done, completion_low_ms=done_low, completion_high_ms=done_high,
            misses=sum(map(miss, alt.values())),
            miss_to_hit=sum(miss(ref[k]) and not miss(alt[k]) for k in ref),
            hit_to_miss=sum(miss(alt[k]) and not miss(ref[k]) for k in ref),
            harness_requests_per_s=throughput[policy], **resources(every[policy]))
    return out


def main():
    runs = {d.name: summarize(d / "requests.csv") for d in sorted(HERE.glob("sep0*_tier_*")) if (d / "requests.csv").exists()}
    (HERE / "summary.json").write_text(json.dumps(runs, indent=2) + "\n")
    for name, s in runs.items():
        lru = s["lru"]
        print(f"\n{name}: LRU TTFT {s['lru_ms']:.1f} ms, completion {s['lru_latency_ms']:.0f} ms, "
              f"{s['lru_misses']}/{s['returns']} returns miss, GPU KV mean {lru['gpu_kv_mean_mib']:.1f} MiB, "
              f"restore {lru['cpu_restore_tokens']:,} / prefill {lru['computed_prefill_tokens']:,} tokens")
        for policy, d in s["policies"].items():
            print(f"  {policy:26s} TTFT {d['saved_ms']:+6.2f} ms [{d['low_ms']:+6.2f}, {d['high_ms']:+6.2f}]"
                  f" {d['saved_percent']:+5.1f}%  completion {d['completion_saved_ms']:+6.2f} ms"
                  f" [{d['completion_low_ms']:+6.2f}, {d['completion_high_ms']:+6.2f}]"
                  f"  misses {d['misses']:3d} +{d['miss_to_hit']}/-{d['hit_to_miss']}"
                  f"  GPU KV {d['gpu_kv_mean_mib']:5.1f} MiB  restore {d['cpu_restore_tokens']:,}"
                  f"  prefill {d['computed_prefill_tokens']:,}  expired {d['ttl_expired_blocks']}")


if __name__ == "__main__":
    main()
