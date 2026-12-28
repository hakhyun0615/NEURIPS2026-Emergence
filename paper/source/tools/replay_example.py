"""Check Fig. 1B offline, optionally replaying the pinned local Pythia checkpoint.

python tools/replay_example.py --check
python tools/replay_example.py --checkpoint /path/to/step1000

Only replay requires NumPy, PyTorch and transformers. The local directory
must contain config.json and pytorch_model.bin from the revision recorded in
evidence/example_logits.json. No files are fetched or modified.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(name, actual, expected, tolerance=1e-6):
    require(math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0.0),
            f"{name}: {actual!r} vs {expected!r}")


def check(root=ROOT):
    """Check the archived item, its score, and the link to the primary curve."""
    evidence = Path(root) / "evidence"
    data = json.loads((evidence / "example_logits.json").read_text())
    curves = json.loads((evidence / "primary_curves.json").read_text())
    item = data["example"]
    scores = data["prompt_scores"]
    require(data["curve_key"] == "pythia-160m/induction/seed7" and data["step"] == 1000,
            "Unexpected run for Fig. 1B")
    require(len(scores) == data["n_prompts"] == 100 and data["vocab_size"] == 50304,
            "Unexpected batch or vocabulary size")
    require(item["prompt"] == 16 and item["target"] == " Past" and item["prediction"] == ")"
            and item["prediction_id"] != item["target_id"] and item["target_rank"] > 1
            and item["prediction_logit"] > item["target_logit"] > item["vocab_mean"],
            "Example must be a wrong prediction with a positive centered target logit")
    close("centered target", item["target_logit"] - item["vocab_mean"], item["score"])
    close("prompt 16", scores[item["prompt"] - 1], item["score"])
    # Per-row and batched float32 reductions can round differently.
    close("100-prompt mean", math.fsum(scores) / len(scores), data["replay_mean"])
    stored = curves["rows"][data["curve_key"]]["behavior"][curves["steps"].index(data["step"])]
    close("archived curve", stored, data["reference_mean"], 1e-12)
    close("replay vs archived curve", data["replay_mean"], stored, 1e-4)
    return data


def prompts(data):
    """Regenerate exactly the clean inputs and targets from InductionTask."""
    import numpy as np
    rng = np.random.default_rng(data["prompt_seed"])
    low, high = 100, data["vocab_size"] - 100
    length = data["prompt_length"]
    pairs = []
    for _ in range(data["n_prompts"]):
        tokens = rng.integers(low, high, size=length).tolist()
        cue = int(rng.integers(low, high))
        target = int(rng.integers(low, high))
        while target == cue:
            target = int(rng.integers(low, high))
        pos = int(rng.integers(2, length // 3))
        tokens[pos] = tokens[-1] = cue
        tokens[pos + 1] = target
        rng.integers(low, high)  # Original generator also draws a corrupted last token.
        pairs.append([tokens, target])
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    require(digest == data["prompt_sha256"], "Prompt set mismatch")
    return pairs


def verify_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == expected, f"SHA-256 mismatch for {path}")


def replay(data, folder):
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    config, weights = folder / "config.json", folder / "pytorch_model.bin"
    verify_file(config, data["config_sha256"])
    verify_file(weights, data["weight_sha256"])
    torch.set_num_threads(5)
    cfg = GPTNeoXConfig.from_json_file(str(config))
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    model = GPTNeoXForCausalLM(cfg).float().eval()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    missing, extra = model.load_state_dict(state, strict=False)
    del state
    buffers = (".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq")
    require(not missing and all(key.endswith(buffers) for key in extra),
            f"Checkpoint mismatch: {missing}, {extra}")
    require(model.embed_out.bias is None and cfg.vocab_size == data["vocab_size"],
            "Unexpected output projection")
    item = data["example"]
    i = item["prompt"] - 1
    pairs = prompts(data)
    tokens, target = pairs[i]
    require(tokens[-1] == item["cue_id"] and target == item["target_id"]
            and (tokens[-1], target) in zip(tokens, tokens[1:]), "Cue and target mismatch")
    with torch.inference_mode():
        x = torch.tensor([p[0] for p in pairs])
        targets = torch.tensor([p[1] for p in pairs])
        vectors, outputs = [], []
        for batch in x.split(data["batch_size"]):
            h = model.gpt_neox(batch, use_cache=False).last_hidden_state[:, -1, :]
            vectors.append(h)
            outputs.append(model.embed_out(h))
        z = torch.cat(outputs)
        h = torch.cat(vectors)[i]
        row = z[i]
        guess = int(row.argmax())
        require(guess == item["prediction_id"], "Top token changed")
        require(int((row > row[target]).sum()) + 1 == item["target_rank"], "Target rank changed")
        for label, token in (("prediction", guess), ("target", target)):
            dot = torch.dot(h, model.embed_out.weight[token]).item()
            close(label + " projection", dot, row[token].item(), 1e-4)
            close(label + " logit", row[token].item(), item[label + "_logit"], 1e-3)
        for name, token in data["other_token_ids"].items():
            close(name, row[token].item(), item["other_logits"][name], 1e-3)
        close("vocabulary mean", row.mean().item(), item["vocab_mean"], 1e-3)
        scores = z[torch.arange(len(pairs)), targets] - z.mean(1)
        for n, (actual, saved) in enumerate(zip(scores.tolist(), data["prompt_scores"]), 1):
            close(f"prompt {n}", actual, saved, 1e-3)
        close("recomputed mean", scores.double().mean().item(), data["reference_mean"], 1e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check archived values only (default)")
    mode.add_argument("--checkpoint", type=Path, help="also replay the local checkpoint")
    args = parser.parse_args()
    data = check()
    if args.checkpoint:
        replay(data, args.checkpoint)
        print("Local replay matched both output projections and all 100 prompt scores.")
    example = data["example"]
    print(f"Fig. 1B: predicted {example['prediction']!r} ({example['prediction_logit']:.2f}), "
          f"target {example['target']!r}, {example['target_logit']:.2f} - "
          f"({example['vocab_mean']:.2f}) = {example['score']:.2f}. "
          f"Batch mean differs from archived curve by {abs(data['reference_mean'] - data['replay_mean']):.3g}.")
