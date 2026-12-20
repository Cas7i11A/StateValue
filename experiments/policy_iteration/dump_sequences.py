"""Cache per-session request sequences from a calibration trace.

Unlike ``training_rows``, this keeps every adjacent request pair, including
gaps after a response without tool calls, and marks the session's last
request as having no next request. Each session becomes a list of
[tool_type, gap_s or None] in request order.

Usage: python -m experiments.policy_iteration.dump_sequences OUT.json TRACE [TRACE ...]
"""
import json
import sys
from pathlib import Path

from statevalue.policies.sequence_model import sequences


if __name__ == "__main__":
    data = sequences([Path(p) for p in sys.argv[2:]])
    Path(sys.argv[1]).write_text(json.dumps(data))
    requests = sum(len(s) for s in data.values())
    no_tool = [g for s in data.values() for t, g in s if t == "batch:"]
    print("sessions", len(data), "requests", requests, "no-tool responses", len(no_tool),
          "of which last in session", sum(g is None for g in no_tool))
