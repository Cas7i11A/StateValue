"""Compare recovery-cost profiles across models at each prefix length; writes comparison.md."""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
runs = [here.parent / "recovery_cost_profile"] + [p for p in here.iterdir() if (p / "results.json").exists()]
runs.sort(key=lambda p: json.loads((p / "results.json").read_text())["model"]["kv_bytes_per_token"])
lines = ["# Recovery cost by model size", "",
         "Median TTFT (ms) of 10 verified samples per condition; same frozen token IDs, one request at a time.",
         "GPU KV budgets give each model about the same token capacity (the 1.5B profile used 256 MiB, 9,360 tokens).", "",
         "| Model | KV per token | Prefix | Payload | Keep | Restore | Recompute | Restore − keep | Recompute − restore |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for run in runs:
    result = json.loads((run / "results.json").read_text())
    name = result["model"]["name"].split("/")[-1]
    kib = result["model"]["kv_bytes_per_token"] / 1024
    stats = {(r["prefix_tokens"], r["action"]): r["ttft"]["median_ms"] for r in result["statistics"]}
    for effect in result["paired_effects"]:
        n = effect["prefix_tokens"]
        lines.append(f"| {name} | {kib:.0f} KiB | {n:,} | {effect['kv_payload_mib']:.0f} MiB | "
                     f"{stats[(n, 'retain')]:.1f} | {stats[(n, 'offload')]:.1f} | {stats[(n, 'discard')]:.1f} | "
                     f"{effect['gpu_over_cpu_saved_ms']['median']:.1f} | "
                     f"{effect['cpu_restore_saved_ms']['median']:.1f} |")
lines += ["", "The two gap columns are medians of paired per-round differences, so they need not equal the "
          "difference of the medians."]
(here / "comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
