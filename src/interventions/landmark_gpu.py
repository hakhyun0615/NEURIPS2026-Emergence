"""Run missing trajectories or a fixed set of joint interventions from the study directory."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.interventions import effect_matrices, joint_replacement
from src.interventions.checkpoints import ROOT, check


def run(mode, queue, shard, count):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    batches = json.loads((ROOT / "batches.json").read_text())
    if mode == "history":
        jobs = {k: {"py0_docstring": None} for k in Path(queue).read_text().split()}
    else:
        jobs = json.loads(Path(queue).read_text())
    state = None
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    seen = set()
    for name in sorted(jobs)[shard::count]:
        out = dest / (("" if mode == "history" else mode + "-") + name)
        if out.with_suffix(".json").exists():
            continue
        if not effect_matrices.available(name):
            print("missing", name, flush=True)
            continue
        state = effect_matrices.weights(name, state)
        values, arrays = {}, {}
        for key, choices in sorted(jobs[name].items()):
            batch, task = key.split("_", 1)
            prompts = batches[batch][task]
            if mode == "history":
                effect, clean = effect_matrices.measure(state[1], task, prompts, validate=key not in seen)
                seen.add(key)
                arrays[key] = effect
                arrays[key + "_clean"] = clean
                values[key] = [effect_matrices.erank(effect), float(clean.mean(dtype="float64"))]
            else:
                check(choices == sorted(set(choices)) and choices[0] == "", key)
                with torch.inference_mode():
                    x = joint_replacement.evaluate(state[1], prompts, task, choices, "cuda")
                arrays[key] = x
                values[key] = dict(
                    zip(choices, x.mean(axis=1, dtype=np.float64).tolist(), strict=True)
                )
            print(name, key, len(values[key]), flush=True)
        np.savez_compressed(out.with_suffix(".npz"), **arrays)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"name": name, "values": values}, allow_nan=False) + "\n")
        tmp.replace(out.with_suffix(".json"))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
