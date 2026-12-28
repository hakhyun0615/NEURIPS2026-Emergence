"""When are the early MLPs finished, and what has the model learned by then?

For one Pythia run (model size and training seed) and every checkpoint of the 34-step
grid, this script measures, with forward passes only:

1. the five task scores of the checkpoint itself;
2. transplants between the checkpoint and the final model of the same run. The MLPs of
   the first third of the layers, each with the layer norm that feeds it, are copied
   from step t into the final model. Controls copy the MLPs of the last third or the
   attention blocks of the first third instead, and the reverse direction puts the
   final early MLPs into the model of step t;
3. how far every block has moved in weight space, as one minus the distance to its
   final weights over the distance between its initial and final weights;
4. the similarity (linear CKA) between the outputs of each early MLP at step t and at
   the final step, on the prompts of each task;
5. the loss on a fixed text sample with the full context, with only the previous token
   and with no context, which shows when the model has learned token frequencies and
   when it starts to use more than the last token.

Usage, from a workspace that holds cache/, meta/ and corpus/tokens.npy:

    python -m src.experiments.early_mlp_completion plan            # print the 30 runs
    python -m src.experiments.early_mlp_completion run 160m-1234   # one run, all steps

Checkpoints are fetched at a recorded revision, verified and deleted after use.
The script has not produced results yet. Validate it on one small run first.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(REPO))

from src.interventions.checkpoints import PY_STEPS, ROOT, check, fetch, repo_tag, verify

SIZES = ("70m", "160m", "410m")
SEEDS = ("1234", "1", "2", "3", "4", "5", "6", "7", "8", "9")
TASKS = ("sva4", "induction", "ioi", "factual", "docstring")
FINAL = PY_STEPS[-1]
TEXT = (64, 128)  # sequences and target positions of the text sample
FILES = ("config.json", "pytorch_model.bin")


def runs():
    return [f"{size}-{seed}" for size in SIZES for seed in SEEDS]


def name(run, step):
    return f"{run}-{step}"


def manifest(key):
    """Record the revision and the file digests of a checkpoint once, then reuse the record."""
    index = ROOT / "meta" / f"{key}.json"
    if not index.exists():
        repo, tag = repo_tag(key)
        url = f"https://huggingface.co/api/models/{repo}/revision/{tag}?blobs=true"
        with urllib.request.urlopen(url, timeout=60) as response:
            meta = json.load(response)
        record = {
            "id": meta["id"],
            "sha": meta["sha"],
            "siblings": [s for s in meta["siblings"] if s["rfilename"] in FILES],
        }
        check(record["id"] == repo and len(record["sha"]) == 40, key)
        check({s["rfilename"] for s in record["siblings"]} == set(FILES), f"files of {key}")
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps(record) + "\n")
    return json.loads(index.read_text())


def obtain(key):
    meta = manifest(key)
    files = {s["rfilename"]: s for s in meta["siblings"]}
    for f in FILES:
        path = ROOT / "cache" / key / f
        if not path.exists() or path.stat().st_size != files[f]["size"]:
            check(shutil.disk_usage(ROOT).free > files[f]["size"] + 26_000_000_000, "low disk")
            fetch(f"https://huggingface.co/{meta['id']}/resolve/{meta['sha']}/{f}", path)
        verify(path, files[f])
    return meta["sha"]


def release(key):
    shutil.rmtree(ROOT / "cache" / key, ignore_errors=True)


def state(key):
    import torch

    data = torch.load(ROOT / "cache" / key / "pytorch_model.bin", map_location="cpu", weights_only=True)
    skip = (".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq")
    return {k: v for k, v in data.items() if not k.endswith(skip)}


def build(key, device):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    cfg = GPTNeoXConfig.from_json_file(str(ROOT / "cache" / key / "config.json"))
    check(cfg.vocab_size == 50304 and cfg.use_parallel_residual, f"config of {key}")
    cfg.use_cache = False
    cfg._attn_implementation = "eager"
    return GPTNeoXForCausalLM(cfg).eval().to(device), cfg.num_hidden_layers


def put(model, weights):
    missing, extra = model.load_state_dict(weights, strict=False)
    skip = (".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq")
    check(not extra and all(k.endswith(skip) for k in missing), (missing, extra))


def blocks(layers):
    """Parameter prefixes of each block. An MLP includes the layer norm that feeds it."""
    def mlp(l):
        return (f"gpt_neox.layers.{l}.mlp.", f"gpt_neox.layers.{l}.post_attention_layernorm.")

    def attention(l):
        return (f"gpt_neox.layers.{l}.attention.", f"gpt_neox.layers.{l}.input_layernorm.")

    third = layers // 3
    return {
        "early_mlps": [p for l in range(third) for p in mlp(l)],
        "late_mlps": [p for l in range(layers - third, layers) for p in mlp(l)],
        "early_attention": [p for l in range(third) for p in attention(l)],
    }, {f"mlp{l}": mlp(l) for l in range(layers)} | {f"att{l}": attention(l) for l in range(layers)}


def mixed(base, donor, prefixes):
    """The weights of `base` with every parameter under the prefixes taken from `donor`."""
    out = dict(base)
    moved = [k for k in base if k.startswith(tuple(prefixes))]
    check(moved, prefixes)
    for k in moved:
        out[k] = donor[k]
    return out


def progress(now, start, end, prefixes):
    """Share of the way from the initial to the final weights of a block."""
    import torch

    keys = [k for k in end if k.startswith(tuple(prefixes))]
    gap = torch.sqrt(sum(((end[k] - now[k]).double() ** 2).sum() for k in keys))
    whole = torch.sqrt(sum(((end[k] - start[k]).double() ** 2).sum() for k in keys))
    return float(1 - gap / whole)


def task_scores(model, batches, device, capture=()):
    """Mean score of each task, and the outputs of the listed MLP layers at valid positions."""
    import torch

    from src.interventions.joint_replacement import Batch

    scores, outputs = {}, {}
    for task in TASKS:
        batch = Batch(model, batches[task], task, device)
        kept, hooks = {}, []
        for l in capture:
            def keep(module, inputs, y, l=l):
                kept[l] = y.flatten(0, 1).index_select(0, batch.ids).double()

            hooks.append(model.gpt_neox.layers[l].mlp.register_forward_hook(keep))
        with torch.no_grad():
            value = batch.run("")
        for h in hooks:
            h.remove()
        check(torch.isfinite(value).all(), f"scores of {task}")
        scores[task] = float(value.mean())
        outputs[task] = kept
    return scores, outputs


def cka(x, y):
    """Linear centered kernel alignment between two sets of activations on the same inputs."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    cross = (y.T @ x).pow(2).sum()
    return float(cross / ((x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()))


def text_losses(model, tokens, device):
    """Mean next-token loss with the full context, the previous token only and no context."""
    import torch
    import torch.nn.functional as F

    rows, length = TEXT
    x = torch.tensor(tokens[: rows * (length + 1)].astype(np.int64)).reshape(rows, length + 1).to(device)
    inputs, targets = x[:, :-1], x[:, 1:]
    with torch.no_grad():
        full = model(input_ids=inputs).logits
        last = model(input_ids=inputs.reshape(-1, 1)).logits[:, 0]
        none = model(input_ids=torch.zeros((1, 1), dtype=torch.long, device=device)).logits[0, 0]
    flat = targets.reshape(-1)
    return {
        "full": float(F.cross_entropy(full.reshape(-1, full.shape[-1]).double(), flat)),
        "previous_token": float(F.cross_entropy(last.double(), flat)),
        "no_context": float(F.cross_entropy(none.double().expand(len(flat), -1), flat)),
    }


def measure_run(run, device="cuda"):
    import torch

    out = ROOT / "early_mlp" / f"{run}.json"
    if out.exists():
        print("done", run, flush=True)
        return
    batches = json.loads((REPO / "results/prompt_batches/batches.json").read_text())["py0"]
    tokens = np.load(ROOT / "corpus/tokens.npy", mmap_mode="r")
    started = time.time()
    shas = {}
    for step in (0, FINAL):
        shas[step] = obtain(name(run, step))
    model, layers = build(name(run, FINAL), device)
    groups, single = blocks(layers)
    early = list(range(layers // 3))
    first, last = state(name(run, 0)), state(name(run, FINAL))
    put(model, last)
    final_scores, final_outputs = task_scores(model, batches, device, capture=early)
    records, failed = [], []
    for step in PY_STEPS:
        key = name(run, step)
        try:
            if step not in shas:
                shas[step] = obtain(key)
            now = state(key)
            put(model, now)
            scores, outputs = task_scores(model, batches, device, capture=early)
            record = {
                "step": step,
                "sha": shas[step],
                "scores": scores,
                "text": text_losses(model, tokens, device),
                "progress": {k: progress(now, first, last, p) for k, p in single.items()},
                "cka": {
                    task: {str(l): cka(outputs[task][l], final_outputs[task][l]) for l in early}
                    for task in TASKS
                },
                "into_final": {},
            }
            for group, prefixes in groups.items():
                put(model, mixed(last, now, prefixes))
                record["into_final"][group] = task_scores(model, batches, device)[0]
            put(model, mixed(now, last, groups["early_mlps"]))
            record["final_early_mlps_into_step"] = task_scores(model, batches, device)[0]
            records.append(record)
            print("measured", key, round(time.time() - started), flush=True)
        except Exception as error:  # a missing or broken public checkpoint must not stop the run
            failed.append({"step": step, "error": repr(error)})
            print("FAILED", key, repr(error), flush=True)
        finally:
            if step not in (0, FINAL):
                release(key)
            torch.cuda.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_text(
        json.dumps(
            {
                "run": run,
                "layers": layers,
                "early_layers": early,
                "final_scores": final_scores,
                "records": records,
                "failed": failed,
                "seconds": round(time.time() - started, 1),
            }
        )
        + "\n"
    )
    tmp.replace(out)
    for step in (0, FINAL):
        release(name(run, step))


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        print("\n".join(runs()))
    elif sys.argv[1] == "run":
        for item in sys.argv[2:]:
            check(item in runs(), item)
            measure_run(item)
    else:
        raise SystemExit(__doc__)
