"""A recorded run must retain a runnable package and correct service root."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from statevalue.paths import runtime_sources, snapshot_sources


class SourceSnapshotTest(unittest.TestCase):
    def test_snapshot_remains_runnable_and_services_resolve_recorded_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "source"
            snapshot_sources(snapshot, runtime_sources())
            result = subprocess.run(
                [sys.executable, str(snapshot / "scripts/action_demo.py"), "--help"],
                cwd=tmp, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run(
                [sys.executable, "-c", "import json; from statevalue.baselines.runner import ROOT, provenance; "
                 "print(json.dumps({'root': str(ROOT), 'sources': list(provenance()['source_sha256'])}))"],
                cwd=snapshot, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(Path(report["root"]), snapshot)
            self.assertIn("statevalue.sh", report["sources"])
            self.assertIn("statevalue/cache/actions.py", report["sources"])


if __name__ == "__main__":
    unittest.main()
