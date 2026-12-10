#!/usr/bin/env python3
"""Real GPU policy comparison entry point."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from statevalue.demos.live_policy import main

if __name__ == "__main__":
    main()
