"""Measure clean scores and all individual mean-replacement columns.

Each layer starts from the cached unperturbed residual. We process independent
interventions on the batch axis. Causal self-attention prevents later right
padding from reaching any scored position. Only valid positions enter means.
"""

import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.interventions.checkpoints import ROOT, check, jobs, verify


def weights(name, existing=None):
    path = ROOT / "cache" / name / "pytorch_model.bin"
    index = json.loads((ROOT / "meta" / f"{name}.json").read_text())
    files = {r["rfilename"]: r for r in index["siblings"]}
    cf = ROOT / "cache" / name / "config.json"
    verify(cf, files["config.json"])
    verify(path, files[path.name])
    cfg = GPTNeoXConfig.from_json_file(str(cf))
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    layout = (
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.vocab_size,
        cfg.layer_norm_eps,
        getattr(cfg, "rotary_pct", None),
    )
    if existing is None or existing[0] != layout:
        model = GPTNeoXForCausalLM(cfg).eval().to("cuda")
    else:
        model = existing[1]
    data = torch.load(path, map_location="cpu", weights_only=True)
    missing, other = model.load_state_dict(data, strict=False)
    check(
        not missing
        and all(
            k.endswith((".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq"))
            for k in other
        ),
        (missing, other),
    )
    return layout, model


def erank(x):
    s = np.linalg.svd(x.astype("float64"), compute_uv=False)
    q = s[s > 1e-12] / s[s > 1e-12].sum()
    return float(np.exp(-q @ np.log(q)))


@torch.inference_mode()
def measure(model, task, rows, validate=False):
    body = model.gpt_neox
    layers = body.layers
    norm = body.final_layer_norm
    unembed = model.embed_out
    nheads = model.config.num_attention_heads
    n = len(rows)
    tokens = [torch.tensor(r["clean_tokens"]) for r in rows]
    length = torch.tensor([len(t) for t in tokens], device="cuda")
    x = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True).cuda()
    seq = x.size(1)
    positions = torch.arange(n, device="cuda")
    ids = (
        (torch.arange(seq, device="cuda")[None, :] < length[:, None]).flatten().nonzero().flatten()
    )
    correct = torch.tensor([r["correct_token"] for r in rows], device="cuda")
    wrong = torch.tensor([r["wrong_token"] for r in rows], device="cuda")

    def score(y):
        y = y.view(-1, n, seq, y.shape[-1])[:, positions, length - 1]
        logits = unembed(y)
        baseline = (
            logits.mean(-1) if task in ["induction", "factual"] else logits[:, positions, wrong]
        )
        return logits[:, positions, correct] - baseline

    cache = {}

    def save(module, inputs, kw):
        cache["kwargs"] = {
            k: v for k, v in kw.items() if k not in ["attention_mask", "hidden_states", "head_mask"]
        }

    with ExitStack() as stack:
        stack.callback(layers[0].register_forward_pre_hook(save, with_kwargs=True).remove)
        clean = body(input_ids=x, output_hidden_states=True, use_cache=False)
    baseline = score(clean.last_hidden_state)
    hidden = clean.hidden_states
    kwargs = cache["kwargs"]
    heads = []
    mlps = []
    for i, layer in enumerate(layers):
        proj = layer.attention.dense

        def heads_hook(m, args):
            y = args[0].view(nheads + 1, n, seq, nheads, -1)
            mean = y[0].flatten(0, 1).index_select(0, ids).mean(0)
            cache["head"] = mean
            z = y.clone()
            for h in range(nheads):
                z[h, :, :, h, :] = mean[h]
            return (z.reshape_as(args[0]),)

        def mlp_hook(m, args, y):
            # Last replica has unperturbed attention.
            mean = y[-n:].flatten(0, 1).index_select(0, ids).mean(0)
            cache["mlp"] = mean
            z = y.clone()
            z[-n:] = mean
            return z

        with ExitStack() as stack:
            stack.callback(proj.register_forward_pre_hook(heads_hook).remove)
            stack.callback(layer.mlp.register_forward_hook(mlp_hook).remove)
            y = layer(hidden[i].repeat(nheads + 1, 1, 1), **kwargs)[0]
        for j in range(i + 1, len(layers)):
            y = layers[j](y, **kwargs)[0]
        scores = score(norm(y))
        heads.append(scores[:-1])
        mlps.append(scores[-1:])
        if validate and i in (0, len(layers) // 2, len(layers) - 1):
            for h in [0, nheads - 1, nheads]:

                def single(m, args, h=h):
                    z = args[0].clone().view(n, seq, nheads, -1)
                    z[:, :, h] = cache["head"][h]
                    return (z.reshape_as(args[0]),)

                def whole(m, args, y):
                    return cache["mlp"].expand_as(y)

                with ExitStack() as stack:
                    hook = (
                        proj.register_forward_pre_hook(single)
                        if h < nheads
                        else layer.mlp.register_forward_hook(whole)
                    )
                    stack.callback(hook.remove)
                    ref = score(body(input_ids=x, use_cache=False).last_hidden_state)
                delta = float((scores[h] - ref[0]).abs().max())
                check(delta < 0.002, (task, i, h, delta))
    matrix = (baseline - torch.cat(heads + mlps)).T.contiguous().cpu().numpy()
    check(
        matrix.shape == (100, len(layers) * (nheads + 1)) and np.isfinite(matrix).all(),
        matrix.shape,
    )
    return matrix, baseline[0].cpu().numpy()


def available(name):
    return (ROOT / "cache" / name / "pytorch_model.bin").is_file()


def main(assigned, trial=False, state=None):
    (ROOT / "ranks").mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    batches = json.loads(Path("batches.json").read_text())
    old, seen = state if state else (None, set())
    for name in assigned:
        out = ROOT / "ranks" / name
        if out.with_suffix(".json").exists() and not trial:
            continue
        if not available(name):
            continue
        start = time.monotonic()
        old = weights(name, old)
        results = {}
        arrays = {}
        for b in ["py0", "py3", "py4"]:
            for task, rows in batches[b].items():
                if trial and task not in ("sva4", "induction"):
                    continue
                t = time.monotonic()
                key = b + "_" + task
                matrix, baseline = measure(
                    old[1], task, rows, validate=trial or (old[0], task) not in seen
                )
                seen.add((old[0], task))
                arrays[key] = matrix
                arrays[key + "_clean"] = baseline
                results[key] = [erank(matrix), float(baseline.mean(dtype="float64"))]
                print(name, key, results[key], round(time.monotonic() - t, 3), flush=True)
            if trial:
                break
        if trial:
            continue
        np.savez_compressed(out.with_suffix(".npz"), **arrays)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(name=name, elapsed=time.monotonic() - start, values=results), allow_nan=False
            )
            + "\n"
        )
        tmp.replace(out.with_suffix(".json"))

    return old, seen


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "trial":
        main(sys.argv[2:], True)
    elif phase == "list":
        main(sys.argv[2:])
    else:
        main(jobs(phase)[int(sys.argv[2]) :: int(sys.argv[3])])
