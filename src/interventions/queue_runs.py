"""Distribute distinct checkpoint measurements across independent workers."""

import fcntl
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.interventions.effect_matrices import available, main
from src.interventions.checkpoints import ROOT, jobs


def run(parts):
    target = [r for r in jobs("py") if any(r.startswith(k) for k in parts)]
    ledger = ROOT / "locks"
    ledger.mkdir(exist_ok=True)
    state = None
    for name in target:
        if not available(name) or (ROOT / "ranks" / f"{name}.json").exists():
            continue
        with (ledger / (name + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (ROOT / "ranks" / f"{name}.json").exists():
                continue
            print("starting", name, time.time(), flush=True)
            state = main([name], state=state)


if __name__ == "__main__":
    run(sys.argv[1:] or [""])
