"""Summarize the screens of extra_job.sh: one table per experiment, days pooled.

Usage: python -m experiments.policy_iteration.summarize_extra runs/sim/extra
"""
import json
import sys
from pathlib import Path

from experiments.policy_iteration.screen import summarize

GROUPS = [
    ("1. Model-free and classic baselines, development cohorts (Sep 1-3, Sep 4 seeds 45+), 256 MiB",
     ["baselines-dev-*"]),
    ("1. Baselines, test_std (Sep 4-5 seeds 42-44, the live cohorts)", ["baselines-test_std"]),
    ("1. Baselines, test_fresh (Sep 5 seeds 45+)", ["baselines-test_fresh"]),
    *[(f"2. Sequence model fitted on {d}, test_std + test_fresh", [f"calib-{d}-test_*"])
      for d in ("2026-08-30", "2026-09-01", "2026-09-02", "2026-09-03")],
    ("3. 14B projection (14B recovery profile, 1,755 MiB = 585 blocks), development cohorts", ["q14b-dev-*"]),
    ("3. 14B projection, test_std", ["q14b-test_std"]),
    ("3. 14B projection, test_fresh", ["q14b-test_fresh"]),
]


def main(folder):
    folder = Path(folder)
    for title, patterns in GROUPS:
        files = sorted(f for p in patterns for f in folder.glob(p + ".json"))
        print(f"\n### {title}\nfiles: {', '.join(f.stem for f in files) or 'MISSING'}")
        if not files:
            continue
        rows = [r for f in files for r in json.loads(f.read_text())["rows"]]
        names = list(dict.fromkeys(r["policy"] for r in rows))
        print(summarize(names, rows))


if __name__ == "__main__":
    main(sys.argv[1])
