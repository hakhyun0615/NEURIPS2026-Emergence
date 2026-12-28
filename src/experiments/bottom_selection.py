"""Measure the interventions for components selected at the lowest point of the rank.

`src/interventions/landmark_plan.py` and `src/interventions/bottom_controls.py` list the
component sets. This script evaluates all of them with one implementation, the joint mean
replacement of `src/interventions/joint_replacement.py`. It can also measure single effect matrices,
which the selection needs at checkpoints without a saved matrix.

Usage, from a workspace that holds batches.json, meta/ and jobs.json:

    python -m src.experiments.bottom_selection matrix 70m-5-10000:sva4 ...
    python -m src.experiments.bottom_selection only NAME ...    # listed checkpoints
    python -m src.experiments.bottom_selection run WORKER N     # one of N workers

Checkpoints are fetched at a recorded revision, verified and deleted after use.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(REPO))

from src.experiments.early_mlp_completion import obtain, release
from src.interventions.checkpoints import ROOT, check


def prompts():
    return json.loads((ROOT / "batches.json").read_text())


def precision():
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def matrices(requests):
    from src.interventions import effect_matrices

    precision()
    batches, state = prompts(), None
    (ROOT / "matrices").mkdir(exist_ok=True)
    for request in requests:
        name, task = request.split(":")
        try:
            sha = obtain(name)
            state = effect_matrices.weights(name, state)
            # Compare the printed rank with the saved trajectory. The single-pass check inside
            # effect_matrices.measure is stricter than needed: one prompt differed by 0.0022 logits.
            effect, clean = effect_matrices.measure(state[1], task, batches["py0"][task])
            np.save(ROOT / "matrices" / f"{name}_{task}.npy", effect)
            print(name, task, sha, effect_matrices.erank(effect), float(clean.mean(dtype="float64")), flush=True)
        finally:
            release(name)


def evaluate(names):
    import torch

    from src.interventions import effect_matrices, joint_replacement

    precision()
    batches, state = prompts(), None
    jobs = json.loads((ROOT / "jobs.json").read_text())
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    for name in names:
        out = dest / name
        if out.with_suffix(".json").exists():
            continue
        try:
            sha = obtain(name)
            state = effect_matrices.weights(name, state)
            values, arrays = {}, {}
            for key, choices in sorted(jobs[name].items()):
                batch, task = key.split("_", 1)
                check(choices == sorted(set(choices)) and choices[0] == "", key)
                with torch.inference_mode():
                    x = joint_replacement.evaluate(state[1], batches[batch][task], task, choices, "cuda")
                arrays[key] = x
                values[key] = dict(
                    zip(choices, x.mean(axis=1, dtype=np.float64).tolist(), strict=True)
                )
            np.savez_compressed(out.with_suffix(".npz"), **arrays)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"name": name, "sha": sha, "values": values}, allow_nan=False) + "\n"
            )
            tmp.replace(out.with_suffix(".json"))
            print("measured", name, sum(map(len, values.values())), flush=True)
        except Exception as error:  # a broken public checkpoint must not stop the worker
            print("FAILED", name, repr(error), flush=True)
        finally:
            release(name)


if __name__ == "__main__":
    if sys.argv[1] == "matrix":
        matrices(sys.argv[2:])
    elif sys.argv[1] == "only":
        evaluate(sys.argv[2:])
    elif sys.argv[1] == "run":
        listed = sorted(json.loads((ROOT / "jobs.json").read_text()))
        evaluate(listed[int(sys.argv[2]) :: int(sys.argv[3])])
    else:
        raise SystemExit(__doc__)
