"""Keep the published scores separate from new experiments."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "dataset"))
PILOT = Path(
    os.environ.get("T4T_PILOT", HERE.parents[1] / "resources")
).resolve()
RUN = Path(os.environ.get("T4T_RUN", HERE / "run")).resolve()


def folder(name):
    dest = RUN / name
    dest.mkdir(parents=True, exist_ok=True)
    return dest

DATA = Path(os.environ.get("T4T_DATA", HERE.parent / "results")).resolve()
RESULTS = RUN / "analysis"
