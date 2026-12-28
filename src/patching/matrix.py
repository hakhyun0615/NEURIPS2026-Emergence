"""Patching matrix P computation: heads + MLP sublayers via mean-ablation."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformer_lens import HookedTransformer

from src.data.base import Task, TaskPrompt


def get_component_list(model: HookedTransformer) -> List[Tuple[str, int, int]]:
    """Build ordered list of (type, layer, head_or_minus_one) for all components.

    Components:
      - Attention heads: ('head', layer, head_idx) at hook_z
      - MLP sublayers:   ('mlp', layer, -1)      at hook_mlp_out

    Returns list of length N = n_layers * n_heads + n_layers.
    """
    components: List[Tuple[str, int, int]] = []
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            components.append(("head", layer, head))
    for layer in range(model.cfg.n_layers):
        components.append(("mlp", layer, -1))
    return components


def collect_mean_activations(
    model: HookedTransformer,
    prompts: List[TaskPrompt],
    n_samples: int = 200,
    batch_size: int = 50,
) -> Dict[str, torch.Tensor]:
    """Per-component mean activations (heads at hook_z, MLPs at hook_mlp_out).

    Runs forward passes in batches of ``batch_size`` prompts (padded to the
    max length within the batch, with padding excluded from the mean by
    using the real length per row).

    Averages over (sample, position) pairs; variable-length prompts are
    handled by accumulating only the first ``lengths[i]`` positions per row.
    """
    device = next(model.parameters()).device
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    d_head = model.cfg.d_head
    d_model = model.cfg.d_model

    head_sums = {l: torch.zeros(n_heads, d_head, device=device) for l in range(n_layers)}
    mlp_sums = {l: torch.zeros(d_model, device=device) for l in range(n_layers)}
    total_positions = 0

    use_prompts = prompts[:n_samples]
    hook_filter = lambda name: "hook_z" in name or "hook_mlp_out" in name

    for start in range(0, len(use_prompts), batch_size):
        batch = use_prompts[start : start + batch_size]
        batched_tokens, lengths = _stack_tokens(batch, device)
        with torch.no_grad():
            _, cache = model.run_with_cache(batched_tokens, names_filter=hook_filter)
        for l in range(n_layers):
            z_key = f"blocks.{l}.attn.hook_z"
            if z_key in cache:
                z = cache[z_key]  # [B, max_len, n_heads, d_head]
                for b, L in enumerate(lengths):
                    head_sums[l] += z[b, :L].sum(dim=0)
            mlp_key = f"blocks.{l}.hook_mlp_out"
            if mlp_key in cache:
                mo = cache[mlp_key]  # [B, max_len, d_model]
                for b, L in enumerate(lengths):
                    mlp_sums[l] += mo[b, :L].sum(dim=0)
        total_positions += sum(lengths)
        del cache

    mean_acts: Dict[str, torch.Tensor] = {}
    for l in range(n_layers):
        head_mean = (head_sums[l] / max(total_positions, 1)).unsqueeze(0).unsqueeze(0)
        mean_acts[f"blocks.{l}.attn.hook_z"] = head_mean
        mlp_mean = (mlp_sums[l] / max(total_positions, 1)).unsqueeze(0).unsqueeze(0)
        mean_acts[f"blocks.{l}.hook_mlp_out"] = mlp_mean

    return mean_acts


def _stack_tokens(prompts: List[TaskPrompt], device) -> Tuple[torch.Tensor, List[int]]:
    """Stack prompt tokens into [M, max_len] with zero-pad at tail.

    Returns (batched_tokens, original_lengths). Slicing
    ``batched_logits[m:m+1, :lengths[m]]`` recovers the per-prompt logits
    with the correct last-position index.
    """
    lengths = [int(p.clean_tokens.shape[0]) for p in prompts]
    max_len = max(lengths)
    batched = torch.zeros(len(prompts), max_len, dtype=torch.long, device=device)
    for m, p in enumerate(prompts):
        batched[m, : lengths[m]] = p.clean_tokens.to(device)
    return batched, lengths


def compute_patching_matrix(
    model: HookedTransformer,
    task: Task,
    prompts: List[TaskPrompt],
    mean_acts: Dict[str, torch.Tensor],
    M: int = 100,
    verbose: bool = False,
) -> np.ndarray:
    """Build P ∈ R^{M × N} where N = n_layers * n_heads + n_layers.

    P[m, j] = clean_metric - patched_metric for component j on prompt m, with the
    activation of component j replaced by its mean over the prompts. One batched
    forward pass per component (batch size = M).
    """
    device = next(model.parameters()).device
    components = get_component_list(model)
    N = len(components)
    use_prompts = prompts[:M]
    P = np.zeros((len(use_prompts), N), dtype=np.float32)

    batched_tokens, lengths = _stack_tokens(use_prompts, device)

    # Clean forward pass once
    with torch.no_grad():
        clean_logits = model(batched_tokens)  # [M, max_len, vocab]

    clean_vals = np.zeros(len(use_prompts), dtype=np.float32)
    for m in range(len(use_prompts)):
        task.set_prompt_idx(m)
        clean_vals[m] = task.metric(clean_logits[m : m + 1, : lengths[m]], use_prompts[m])

    t0 = time.time()
    for j, (comp_type, layer, head_idx) in enumerate(components):
        if comp_type == "head":
            hook_name = f"blocks.{layer}.attn.hook_z"
            mean_act = mean_acts[hook_name].to(device)

            def hook(act, hook, _h=head_idx, _m=mean_act):
                new = act.clone()
                new[:, :, _h, :] = _m[0, 0, _h, :]
                return new
        else:  # mlp
            hook_name = f"blocks.{layer}.hook_mlp_out"
            mean_act = mean_acts[hook_name].to(device)

            def hook(act, hook, _m=mean_act):
                return _m.expand_as(act)

        with torch.no_grad():
            patched_logits = model.run_with_hooks(batched_tokens, fwd_hooks=[(hook_name, hook)])

        for m in range(len(use_prompts)):
            task.set_prompt_idx(m)
            patched_val = task.metric(patched_logits[m : m + 1, : lengths[m]], use_prompts[m])
            P[m, j] = clean_vals[m] - patched_val

        if verbose and ((j + 1) % 50 == 0 or j == N - 1):
            elapsed = time.time() - t0
            print(f"  P: comp {j + 1}/{N} ({elapsed:.0f}s)")

    return P
