"""GPT-NeoX loading and mean interventions on fixed token sequences."""

import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

B = Path(__file__).resolve().parent
F = 143000
T = ("sva4", "induction", "ioi", "factual", "docstring")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(code, device, root=B):
    directory = root / "cache" / code
    manifest = json.loads((root / "meta" / (code + ".json")).read_text())
    files = {x["rfilename"]: x for x in manifest["siblings"]}
    w = directory / "pytorch_model.bin"
    assert digest(w) == files[w.name]["lfs"]["sha256"]
    cf = directory / "config.json"
    assert (
        hashlib.sha1(f"blob {cf.stat().st_size}\0".encode() + cf.read_bytes()).hexdigest()
        == files[cf.name]["blobId"]
    )
    cfg = GPTNeoXConfig.from_json_file(str(cf))
    assert (
        cfg.vocab_size == 50304
        and cfg.use_parallel_residual
        and cfg.hidden_size // cfg.num_attention_heads == 64
    )
    cfg.use_cache = False
    cfg._attn_implementation = "eager"
    raw = torch.load(w, map_location="cpu", weights_only=True)
    model = GPTNeoXForCausalLM(cfg).eval()
    missing, extra = model.load_state_dict(raw, strict=False)
    assert not missing and all(
        k.endswith((".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq"))
        for k in extra
    ), (missing, extra)
    del raw
    return model.to(device), manifest["sha"]


def components(key):
    return frozenset(key.split(",")) if key else frozenset()


def part_order(x):
    return (x.startswith("m"), *map(int, x[1:].split(".")))


def label(parts):
    return ",".join(sorted(parts, key=part_order))


class Batch:
    def __init__(self, model, prompts, task, device):
        self.model = model
        assert len(prompts) == 100 and all(p["answer_pos"] == -1 for p in prompts)
        self.task = task
        tokens = [torch.tensor(p["clean_tokens"]) for p in prompts]
        self.x = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True).to(device)
        self.rows = torch.arange(len(tokens), device=device)
        self.last = torch.tensor([len(x) - 1 for x in tokens], device=device)
        valid = torch.arange(self.x.shape[1], device=device)[None, :] <= self.last[:, None]
        self.ids = valid.flatten().nonzero().flatten()
        self.correct = torch.tensor([p["correct_token"] for p in prompts], device=device)
        self.wrong = torch.tensor([p["wrong_token"] for p in prompts], device=device)
        self.means = {}
        self.heads = model.config.num_attention_heads

    def run(self, key, collect=False):
        groups = defaultdict(list)
        for part in components(key):
            l, *h = map(int, part[1:].split("."))
            groups[part[0], l].extend(h)
        with ExitStack() as stack:
            for (typ, l), ids in groups.items():
                block = self.model.gpt_neox.layers[l]
                if typ == "m":

                    def post(module, inputs, y, l=l):
                        if collect:
                            self.means["m", l] = y.flatten(0, 1).index_select(0, self.ids).mean(0)
                            return None
                        return self.means["m", l].expand_as(y)

                    hook = block.mlp.register_forward_hook(post)
                else:
                    assert typ == "h" and ids

                    def pre(module, inputs, l=l, ids=ids):
                        z = inputs[0].reshape(*self.x.shape, self.heads, 64)
                        if collect:
                            self.means["h", l] = z.flatten(0, 1).index_select(0, self.ids).mean(0)
                            return None
                        out = z.clone()
                        for h in ids:
                            out[:, :, h, :] = self.means["h", l][h]
                        return (out.reshape_as(inputs[0]),)

                    hook = block.attention.dense.register_forward_pre_hook(pre)
                stack.callback(hook.remove)
            hidden = self.model.gpt_neox(input_ids=self.x).last_hidden_state
        logits = self.model.embed_out(hidden[self.rows, self.last])
        base = (
            logits.mean(-1)
            if self.task in ("factual", "induction")
            else logits[self.rows, self.wrong]
        )
        scores = logits[self.rows, self.correct] - base
        return scores


def evaluate(model, prompt, task, parts, device):
    b = Batch(model, prompt, task, device)
    assert parts[0] == "" and len(parts) == len(set(parts))
    clean = b.run(label(set.union(*[set(components(k)) for k in parts])), collect=True)
    scores = torch.stack([clean] + [b.run(k) for k in parts[1:]]).cpu().numpy()
    assert scores.shape == (len(parts), 100) and np.isfinite(scores).all()
    return scores
