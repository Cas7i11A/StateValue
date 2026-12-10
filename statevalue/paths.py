"""Project paths and complete runtime-source snapshots for experiment runners."""
from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def runtime_sources():
    """Return stable relative paths, including package files and CLI entry points."""
    paths = [PROJECT_ROOT / "statevalue.sh"]
    for folder in ("statevalue", "scripts"):
        paths.extend((PROJECT_ROOT / folder).rglob("*.py"))
    return tuple(sorted(str(p.relative_to(PROJECT_ROOT)) for p in paths))


def snapshot_sources(destination, names):
    """Preserve the package hierarchy so recorded implementations stay usable."""
    destination = Path(destination)
    for name in names:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, target)
