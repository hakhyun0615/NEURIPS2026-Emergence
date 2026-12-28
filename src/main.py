"""Main experiment runner: track spectral measures across Pythia checkpoints."""

from __future__ import annotations

import os

os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

# TransformerLens bug: for Pythia checkpoints it does
#   token = os.environ.get("HF_TOKEN", "")  →  token=""  →  "Bearer " header
# Fix: patch AutoModelForCausalLM.from_pretrained to strip empty token
from transformers import AutoModelForCausalLM as _AMCLM

_orig_from_pretrained = _AMCLM.from_pretrained.__func__


@classmethod
def _safe_from_pretrained(cls, *a, **kw):
    if kw.get("token", None) == "":
        kw["token"] = None
    return _orig_from_pretrained(cls, *a, **kw)


_AMCLM.from_pretrained = _safe_from_pretrained

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from transformer_lens import HookedTransformer

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.measurement_io import (
    MeasurementConflict,
    prepare_measurements,
    saved_checkpoint,
    write_json,
    write_matrix,
)
from src.data.ioi import IOITask
from src.data.induction import InductionTask
from src.data.factual import FactualRecallTask
from src.data.sva import SVA4Task
from src.data.docstring import DocstringTask
from src.patching.matrix import collect_mean_activations, compute_patching_matrix
from src.spectral.measures import compute_all_measures
from src.spectral.groups import discover_groups
from src.analysis.events import detect_emergence
from src.models.custom_loader import is_custom_variant, load_by_name

TASK_CLASSES = {
    "ioi": IOITask,
    "induction": InductionTask,
    "factual": FactualRecallTask,
    "sva4": SVA4Task,
    "docstring": DocstringTask,
}

MODEL_MAP = {
    "pythia-14m": "EleutherAI/pythia-14m",
    "pythia-31m": "EleutherAI/pythia-31m",
    "pythia-70m": "EleutherAI/pythia-70m",
    "pythia-160m": "EleutherAI/pythia-160m",
    "pythia-410m": "EleutherAI/pythia-410m",
    "pythia-1b": "EleutherAI/pythia-1b",
    "pythia-2.8b": "EleutherAI/pythia-2.8b-deduped",
    # PolyPythias: officially supported by TransformerLens (3 seeds)
    "pythia-160m-seed1": "EleutherAI/pythia-160m-seed1",
    "pythia-160m-seed2": "EleutherAI/pythia-160m-seed2",
    "pythia-160m-seed3": "EleutherAI/pythia-160m-seed3",
}
# All non-TL-supported variants are handled via src.models.custom_loader
# (14m/31m/70m/410m × seed 1-9, 160m seed 4-9, 160m data-seed/weight-seed 1-3).
# We only require that --model matches a key in VARIANT_MAP for custom loading.

# Pythia has 154 checkpoints: initial 11 (step 0,1,2,4,8,16,32,64,128,256,512)
# + 143 every 1000 steps (1000,2000,...,143000).
# Phase 1: initial 11 + every 10000 step = 25 checkpoints (coarse scan)
PHASE1_STEPS = [
    0,
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,  # initial 11
    10000,
    20000,
    30000,
    40000,
    50000,
    60000,
    70000,
    80000,
    90000,
    100000,
    110000,
    120000,
    130000,
    143000,  # every 10k, 14 more
]  # total: 25


def run_one_checkpoint(
    model_name: str,
    step: int,
    task_name: str,
    M: int,
    seed: int,
    device: str,
    output_dir: Path,
) -> Dict:
    """All measurements for one (model, step, task)."""
    prepare_measurements(output_dir, model_name, task_name, M, seed, "mean")
    cached = saved_checkpoint(output_dir, step)
    if cached is not None:
        print(f"  [SKIP] step {step}")
        return cached

    t0 = time.time()
    print(f"\n--- Step {step} ---")

    # Load checkpoint — use custom loader for non-TL-supported variants
    short_name = model_name.replace("EleutherAI/", "")
    if is_custom_variant(short_name):
        print(f"  Loading {model_name} step={step} via custom loader...")
        model = load_by_name(short_name, step=step, device=device)
    else:
        print(f"  Loading {model_name} step={step}...")
        model = HookedTransformer.from_pretrained(
            model_name,
            checkpoint_value=step,
            device=device,
        )

    # Create the task and its prompt batch.
    task_cls = TASK_CLASSES[task_name]
    task = task_cls(model, model.tokenizer, n_prompts=M, seed=seed)
    prompts = task.generate_prompts()

    # 1. Performance
    perf = task.measure_performance(prompts)
    print(f"  Performance: {perf:.4f}")

    # 2. Patching matrix (heads + MLPs, N = n_heads_total + n_layers)
    mean_acts = collect_mean_activations(model, prompts, n_samples=min(200, len(prompts)))
    P = compute_patching_matrix(model, task, prompts, mean_acts, M=M, verbose=True)

    # 3. Groups
    groups, n_groups = discover_groups(P)

    # 4. Spectral measures
    spectral = compute_all_measures(P, groups=groups)

    elapsed = time.time() - t0

    result = {
        "step": step,
        "performance": perf,
        "erank": spectral.erank,
        "s_90": spectral.s_90,
        "s_95": spectral.s_95,
        "top1_variance": spectral.top1_variance,
        "spectral_gap": spectral.spectral_gap,
        "participation_ratio": spectral.participation_ratio,
        "s_group": spectral.s_group,
        "modularity_ratio": spectral.modularity_ratio,
        "n_groups": spectral.n_groups,
        "singular_values": spectral.singular_values,
        "elapsed": elapsed,
    }

    write_json(output_dir / f"step{step}.json", result)
    write_matrix(output_dir / f"step{step}_P.npy", P)

    print(
        f"  s={spectral.erank:.1f} s_g={spectral.s_group or 0:.2f} "
        f"r={spectral.modularity_ratio or 0:.1f} ({elapsed:.0f}s)"
    )

    del model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=str,
        default="pythia-410m",
        help="Short name: pythia-{14m,31m,70m,160m,410m,1b,2.8b} or "
        "any key in src.models.custom_loader.VARIANT_MAP",
    )
    parser.add_argument("--task", type=str, default="ioi", choices=list(TASK_CLASSES.keys()))
    parser.add_argument("--phase", type=str, default="pilot", choices=["pilot", "main"])
    parser.add_argument("--checkpoints", type=int, nargs="+", default=None)
    parser.add_argument("--M", type=int, default=100)
    parser.add_argument(
        "--seed", type=int, default=0, help="Task prompt seed (run with 0,1,2 for robustness)"
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    if args.M <= 0:
        parser.error("--M must be positive")

    if args.model in MODEL_MAP:
        model_name = MODEL_MAP[args.model]
    elif is_custom_variant(args.model):
        # Short name resolves through VARIANT_MAP → (hf_name, size_base)
        from src.models.custom_loader import VARIANT_MAP

        model_name = VARIANT_MAP[args.model][0]
    else:
        parser.error(f"Unknown model {args.model!r}; add to MODEL_MAP or VARIANT_MAP.")
    steps = sorted(set(args.checkpoints or PHASE1_STEPS))
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = ROOT / "outputs" / args.phase / args.model / args.task

    print(f"{'=' * 60}")
    print(f"  {args.model} × {args.task} × {len(steps)} checkpoints (Phase 1)")
    print(f"  M={args.M}, device={args.device}")
    print(f"  output: {output_dir}")
    print(f"{'=' * 60}")

    # Phase 1: coarse scan
    # Some PolyPythias checkpoints are broken on HF (missing config fields or
    # missing weight files — e.g. pythia-410m-seed9 step=40000). Skip those and
    # keep going instead of aborting the whole run.
    results = []
    for step in steps:
        try:
            r = run_one_checkpoint(
                model_name,
                step,
                args.task,
                args.M,
                args.seed,
                args.device,
                output_dir,
            )
        except (MeasurementConflict, json.JSONDecodeError) as error:
            parser.error(str(error))
        except Exception as e:
            print(f"  [SKIP] step {step} failed: {type(e).__name__}: {e}")
            continue
        results.append(r)

    if not results:
        raise SystemExit("No checkpoints completed. See the failures above.")

    # Phase 2: adaptive dense scan around emergence
    # After Phase 1, detect emergence and add ±10000 step window at every 1000 steps
    if args.phase == "main" and args.checkpoints is None and len(results) > 3:
        steps_arr = np.array([r["step"] for r in results])
        perf_arr = np.array([r["performance"] for r in results])
        emergence = detect_emergence(steps_arr, perf_arr)

        if emergence.get("emergence_step") is not None:
            e_step = emergence["emergence_step"]
            zoom_start = max(0, e_step - 10000)
            zoom_end = min(143000, e_step + 10000)
            phase2_steps = list(range(zoom_start, zoom_end + 1, 1000))
            phase2_steps = [s for s in phase2_steps if s not in set(steps)]

            print(f"\n  Phase 2: dense scan around emergence (step {e_step})")
            print(f"  {len(phase2_steps)} additional checkpoints in [{zoom_start}, {zoom_end}]")

            for step in phase2_steps:
                r = run_one_checkpoint(
                    model_name,
                    step,
                    args.task,
                    args.M,
                    args.seed,
                    args.device,
                    output_dir,
                )
                results.append(r)

            results.sort(key=lambda r: r["step"])

    # Summary
    steps_arr = np.array([r["step"] for r in results])
    perf_arr = np.array([r["performance"] for r in results])
    if len(results) > 3:
        emergence = detect_emergence(steps_arr, perf_arr)
    else:
        emergence = {
            "emergence_step": None,
            "emergence_idx": None,
            "status": "insufficient_checkpoints",
        }

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Step':>8} {'Perf':>8} {'s':>6} {'s_grp':>6} {'r':>6} {'σ₁var':>6}")
    for r in results:
        sg = r.get("s_group") or 0
        mr = r.get("modularity_ratio") or 0
        print(
            f"  {r['step']:>8} {r['performance']:>8.3f} {r['erank']:>6.1f} "
            f"{sg:>6.2f} {mr:>6.1f} {r['top1_variance']:>6.3f}"
        )

    if emergence.get("status") == "insufficient_checkpoints":
        print("  Emergence requires three baseline checkpoints and at least one later checkpoint.")
    elif emergence["emergence_step"] is None:
        print("  The behavioral score did not reach the threshold after the baseline.")
    else:
        print(f"  Emergence at step {emergence['emergence_step']}")

    # Save summary
    summary = {"model": args.model, "task": args.task, "results": results, "emergence": emergence}
    write_json(output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
