"""Custom loader for PolyPythias and decoupled-seed Pythia variants.

TransformerLens officially supports only pythia-160m-seed{1,2,3} from the
PolyPythias family (ICLR 2025). For every other (size, seed) pair — including
14M/31M/70M/410M × seed 1-9 and the 160M data-seed/weight-seed release — we
reuse the canonical Pythia config for that size and inject the seed-specific
HuggingFace weights through the existing GPT-NeoX weight converter.

Public entry point: `load_pythia_variant(hf_name, size_base, step, device)`
  - hf_name: e.g. "EleutherAI/pythia-70m-seed3"
  - size_base: canonical TL-supported model whose config we copy,
               e.g. "EleutherAI/pythia-70m"
  - step: Pythia checkpoint integer (0, 1, 2, 4, 8, ..., 143000)

Returns a `HookedTransformer` populated with the variant weights.
"""

from __future__ import annotations


import torch
from transformer_lens import HookedTransformer
from transformer_lens.loading_from_pretrained import get_pretrained_model_config
from transformer_lens.pretrained.weight_conversions.neox import convert_neox_weights
from transformers import AutoModelForCausalLM, GPTNeoXForCausalLM


def load_pythia_variant(
    hf_name: str,
    size_base: str,
    step: int,
    device: str = "cuda",
) -> HookedTransformer:
    """Load a PolyPythias or decoupled-seed Pythia variant into TransformerLens.

    Parameters
    ----------
    hf_name : str
        HuggingFace repo of the variant, e.g. "EleutherAI/pythia-70m-seed3".
    size_base : str
        TL-supported base of the same architecture, e.g. "EleutherAI/pythia-70m".
        Used only for config lookup; weights are pulled from ``hf_name``.
    step : int
        Pythia checkpoint step (revision=``f"step{step}"``).
    device : str
        Torch device.
    """
    cfg = get_pretrained_model_config(size_base)
    cfg.device = device

    # Some PolyPythias checkpoints have broken config.json missing `model_type`
    # (e.g. pythia-410m-seed9 step=40000). AutoModel fails on those; all Pythia
    # variants are GPT-NeoX, so load that class directly to bypass AutoConfig.
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(
            hf_name, revision=f"step{step}", torch_dtype=torch.float32
        )
    except ValueError as e:
        if "Unrecognized model" not in str(e):
            raise
        hf_model = GPTNeoXForCausalLM.from_pretrained(
            hf_name, revision=f"step{step}", torch_dtype=torch.float32
        )
    state_dict = convert_neox_weights(hf_model, cfg)

    # Build HookedTransformer and apply TransformerLens' default post-load
    # processing (fold_ln, center_writing_weights, center_unembed,
    # fold_value_biases). Without these, raw logit magnitudes differ from
    # TransformerLens.from_pretrained by 100×+, breaking any cross-run metric
    # comparison (see paper §3.2 caveat). The transforms preserve the
    # probability distribution, so any probability-space measurement is
    # unaffected; logit-difference metrics (used by all four tasks here) require
    # this normalization to be comparable across loader paths.
    model = HookedTransformer(cfg)
    model.load_and_process_state_dict(
        state_dict,
        fold_ln=True,
        center_writing_weights=True,
        center_unembed=True,
        fold_value_biases=True,
        refactor_factored_attn_matrices=False,
    )
    model.setup()
    model = model.to(device)
    model.eval()

    del hf_model
    return model


# Mapping from variant name to (hf_name, size_base) pairs for every non-TL
# supported PolyPythias and decoupled-seed model we plan to analyze.
VARIANT_MAP = {
    # 14M seeds
    **{
        f"pythia-14m-seed{s}": (f"EleutherAI/pythia-14m-seed{s}", "EleutherAI/pythia-14m")
        for s in range(1, 10)
    },
    # 31M seeds
    **{
        f"pythia-31m-seed{s}": (f"EleutherAI/pythia-31m-seed{s}", "EleutherAI/pythia-31m")
        for s in range(1, 10)
    },
    # 70M seeds
    **{
        f"pythia-70m-seed{s}": (f"EleutherAI/pythia-70m-seed{s}", "EleutherAI/pythia-70m")
        for s in range(1, 10)
    },
    # 160M seeds 4-9 (1-3 are TL-native; 0 is original pythia-160m)
    **{
        f"pythia-160m-seed{s}": (f"EleutherAI/pythia-160m-seed{s}", "EleutherAI/pythia-160m")
        for s in range(4, 10)
    },
    # 410M seeds
    **{
        f"pythia-410m-seed{s}": (f"EleutherAI/pythia-410m-seed{s}", "EleutherAI/pythia-410m")
        for s in range(1, 10)
    },
    # Decoupled seeds (data vs weight)
    **{
        f"pythia-160m-data-seed{s}": (
            f"EleutherAI/pythia-160m-data-seed{s}",
            "EleutherAI/pythia-160m",
        )
        for s in range(1, 4)
    },
    **{
        f"pythia-160m-weight-seed{s}": (
            f"EleutherAI/pythia-160m-weight-seed{s}",
            "EleutherAI/pythia-160m",
        )
        for s in range(1, 4)
    },
}


def is_custom_variant(model_name: str) -> bool:
    """Return True if model_name requires the custom loader path."""
    return model_name in VARIANT_MAP


def load_by_name(model_name: str, step: int, device: str = "cuda") -> HookedTransformer:
    """Load any variant by its short name (uses `VARIANT_MAP`)."""
    if model_name not in VARIANT_MAP:
        raise KeyError(f"Unknown variant {model_name!r}; add it to VARIANT_MAP.")
    hf_name, size_base = VARIANT_MAP[model_name]
    return load_pythia_variant(hf_name, size_base, step, device)
