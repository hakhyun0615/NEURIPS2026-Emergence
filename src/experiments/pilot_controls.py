"""Evaluate step-zero sets, depth controls and an induction cue control on original Pythia runs.

Run on one size and step per invocation. The final checkpoint selects the head for
the held-out induction test, so run it first. Public checkpoints only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, GPTNeoXTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.analysis.step_zero_sets import SHAPES, TASKS
from src.data.docstring import DocstringTask
from src.data.factual import FactualRecallTask
from src.data.induction import InductionTask
from src.data.ioi import IOITask
from src.data.sva import SVA4Task

CLASSES = dict(
    sva4=SVA4Task,
    induction=InductionTask,
    ioi=IOITask,
    factual=FactualRecallTask,
    docstring=DocstringTask,
)
FINAL = 143000


def load_model(directory, size, step):
    # Pin the exact public revision and verify the weights before deserializing.
    index = json.loads((ROOT / "results/pilot/checkpoints.json").read_text())
    meta = index[f"{size}-{step}"]

    def fetch(name):
        if directory:
            return directory / name
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(f"EleutherAI/{size}", name, revision=meta["revision"], token=False)
        )

    weight_path = fetch("pytorch_model.bin")
    config_path, tokenizer_path = fetch("config.json"), fetch("tokenizer.json")
    for path in (weight_path, config_path, tokenizer_path):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta[path.name]:
                raise ValueError(f"Checksum mismatch for {path.name}")
    config = GPTNeoXConfig.from_json_file(str(config_path))
    if (config.num_hidden_layers, config.num_attention_heads) != SHAPES[size]:
        raise ValueError("Checkpoint architecture mismatch")
    config.use_cache = False
    config._attn_implementation = "eager"
    # TransformerLens initializes the tokenizer with add_bos_token=True.
    tokenizer = GPTNeoXTokenizerFast(tokenizer_file=str(tokenizer_path), add_bos_token=True)
    weights = torch.load(weight_path, map_location="cpu", weights_only=True)
    model = GPTNeoXForCausalLM(config).eval()
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if missing or any(
        not k.endswith((".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq"))
        for k in unexpected
    ):
        raise ValueError((missing, unexpected))
    return model, tokenizer, meta["pytorch_model.bin"]


class Batch:
    def __init__(self, model, tokenizer, task, seed=0):
        self.model = model
        self.task = task
        facade = SimpleNamespace(cfg=SimpleNamespace(d_vocab=model.config.vocab_size))
        self.prompts = CLASSES[task](facade, tokenizer, n_prompts=100, seed=seed).generate_prompts()
        if len(self.prompts) != 100 or any(p.answer_pos != -1 for p in self.prompts):
            raise ValueError("Unexpected task prompt format")
        self.x = torch.nn.utils.rnn.pad_sequence(
            [p.clean_tokens for p in self.prompts], batch_first=True
        )
        self.rows = torch.arange(len(self.x))
        self.last = torch.tensor([len(p.clean_tokens) - 1 for p in self.prompts])
        self.valid = torch.arange(self.x.shape[1])[None, :] <= self.last[:, None]
        self.correct = torch.tensor([p.correct_token for p in self.prompts])
        self.wrong = torch.tensor([p.wrong_token for p in self.prompts])
        self.means = {}
        self.heads = model.config.num_attention_heads
        self.width = model.config.hidden_size // self.heads

    def _install(self, stack, components, collect):
        groups = defaultdict(list)
        for kind, layer, h in components:
            groups[kind, layer].append(h)
        for (kind, layer), heads in groups.items():
            block = self.model.gpt_neox.layers[layer]
            name = kind, layer
            if kind == "mlp":

                def post(module, inputs, output, key=name):
                    if collect:
                        self.means[key] = output[self.valid].mean(0)
                        return None
                    return self.means[key].expand_as(output)

                hook = block.mlp.register_forward_hook(post)
            elif kind == "head":

                def pre(module, inputs, key=name, ids=heads):
                    z = inputs[0].reshape(*self.x.shape, self.heads, self.width)
                    if collect:
                        self.means[key] = z[self.valid].mean(0)
                        return None
                    replaced = z.clone()
                    replaced[:, :, ids] = self.means[key][ids]
                    return (replaced.reshape_as(inputs[0]),)

                hook = block.attention.dense.register_forward_pre_hook(pre)
            else:
                raise ValueError(kind)
            stack.callback(hook.remove)

    def run(self, components=(), *, collect=False, broken=False, attention=False):
        """Compute one score per prompt and optionally the attention to the successor of the first cue."""
        x = torch.stack([p.corrupt_tokens for p in self.prompts]) if broken else self.x
        with ExitStack() as stack:
            self._install(stack, components, collect)
            output = self.model.gpt_neox(input_ids=x, output_attentions=attention)
        # Only the final real position is scored. Centre logits as in the TransformerLens readout.
        logits = self.model.embed_out(output.last_hidden_state[self.rows, self.last])
        baseline = (
            logits.mean(-1)
            if self.task in ("factual", "induction")
            else logits[self.rows, self.wrong]
        )
        score = logits[self.rows, self.correct] - baseline
        if not attention:
            return score
        matches = (self.x[:, :-1] == self.x[:, -1:]) & (self.x[:, 1:] == self.correct[:, None])
        if not torch.all(matches.sum(1) == 1) or (broken and torch.any(self.x[:, -1] == x[:, -1])):
            raise ValueError("Ambiguous induction cue")
        successor = matches.int().argmax(1) + 1
        weights = torch.stack([a[self.rows, :, -1, successor] for a in output.attentions], dim=1)
        return score, weights


def compare_sets(batch, record, plan):
    task = batch.task
    selected = record["selection"][task]["components"]
    choices = [selected, plan["initial"], *plan["depth"]]
    components = sorted({tuple(c) for s in choices for c in s})
    clean = batch.run(components, collect=True)
    scores = {}

    def ablated(parts):
        key = tuple(sorted(map(tuple, parts)))
        if key not in scores:
            scores[key] = batch.run(key).double().mean().item()
        return scores[key]

    result = {
        "clean": clean.double().mean().item(),
        "selected": ablated(selected),
        "initial": ablated(plan["initial"]),
        "depth": [ablated(draw) for draw in plan["depth"]],
    }
    reference = record["evaluations"][str(FINAL)][task]
    delta = max(
        abs(result["clean"] - reference["clean"]), abs(result["selected"] - reference["full"][task])
    )
    if delta > 1e-3:
        raise ValueError(
            f"{task}: clean or joint score disagrees with stored value by {delta:.6g}: {result}, expected {reference['clean']}, {reference['full'][task]}"
        )
    return result


def cue_control(model, tokenizer, frozen=None):
    """Choose one head on prompt seed 1 at the last checkpoint. Evaluate only on seed 0."""
    if frozen is None:
        selection = Batch(model, tokenizer, "induction", seed=1)
        _, match = selection.run(attention=True)
        _, changed = selection.run(broken=True, attention=True)
        gap = (match - changed).mean(0)
        layer, head = map(int, np.unravel_index(int(gap.argmax()), gap.shape))
    else:
        layer, head = frozen
    probe = Batch(model, tokenizer, "induction", seed=0)
    chosen = [("head", layer, head)]
    clean, a = probe.run(chosen, collect=True, attention=True)
    corrupt, b = probe.run(broken=True, attention=True)
    diff = (a - b)[:, layer, :]
    rest = [h for h in range(probe.heads) if h != head]
    result = {
        "layer": layer,
        "head": head,
        "attention_clean": a[:, layer, head].mean().item(),
        "attention_changed": b[:, layer, head].mean().item(),
        "layer_peers_gap": diff[:, rest].mean().item(),
        "positive_prompts": int((diff[:, head] > 0).sum()),
        "score_gap": (clean - corrupt).mean().item(),
    }
    if frozen is None:
        for name, parts in [
            ("selected", chosen),
            ("neighbor", [("head", layer, (head + 1) % probe.heads)]),
        ]:
            result[name + "_gap"] = (probe.run(parts) - probe.run(parts, broken=True)).mean().item()
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SHAPES, required=True)
    parser.add_argument("--step", type=int, choices=[0, 512, 1000, FINAL], default=FINAL)
    parser.add_argument("--local-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "controls")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    size, step = args.size, args.step
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{size}-{step}.json"
    if path.exists():
        parser.error(f"Already exists: {path}")
    frozen = None
    if step != FINAL:
        prior = json.loads((args.output / f"{size}-{FINAL}.json").read_text())["cue"]
        frozen = prior["layer"], prior["head"]
    start = time.monotonic()
    model, tokenizer, digest = load_model(args.local_checkpoint, size, step)
    print(size, step, "loaded", time.monotonic() - start, flush=True)
    result = {"model": size, "training_seed": 1234, "step": step, "sha256": digest, "prompts": 100}
    result["cue"] = cue_control(model, tokenizer, frozen)
    print("cue", result["cue"], time.monotonic() - start, flush=True)
    if step == FINAL:
        result["tasks"] = {}
        entries = [
            json.loads(line)
            for line in (ROOT / "results/cross_task_ablation/ablations.jsonl").read_text().splitlines()
        ]
        record = next(r for r in entries if r["size"] == size and r["seed"] == 1234)
        plans = {
            r["id"]: r
            for r in map(json.loads, (ROOT / "results/pilot/step_zero_sets.jsonl").read_text().splitlines())
        }
        for task in TASKS:
            key = f"{size}/{task}/seed1234"
            measured = compare_sets(Batch(model, tokenizer, task), record, plans[key])
            result["tasks"][task] = measured
            print(task, measured, time.monotonic() - start, flush=True)
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
