#!/usr/bin/env python3
"""Command entry point; implementation: statevalue.workloads.trace."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from statevalue.workloads.trace import main


if __name__ == "__main__":
    raise SystemExit(main())
