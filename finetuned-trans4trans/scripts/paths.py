"""Keep reruns separate from the results we submitted."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SAVED = PROJECT / "results"
BENCH = Path(
    os.environ.get(
        "T4T_BENCH", PROJECT.parent / "resources/benchmark"
    )
).resolve()
RUN = Path(os.environ.get("T4T_RUN", HERE / "run")).resolve()


def start_run():
    (RUN / "cache").mkdir(parents=True, exist_ok=True)
    os.chdir(RUN)
