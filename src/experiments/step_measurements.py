"""Measure score and effect matrix at chosen checkpoints, for every run and task.

By default the script measures the nine checkpoints between step 512 and step 10,000
(steps 1000, 2000, ..., 9000) for every model size, training seed and task, with the
same code path as ``src/main.py``: task score, mean-ablation patching matrix and its
spectral summaries. Each checkpoint is loaded once and reused across tasks.

The measurements are written to a new directory. Saved outputs are never read for
input or modified.

Examples
--------
Single checkpoint on a CPU::

    python src/experiments/step_measurements.py --sizes pythia-70m --seeds 1234 --steps 1000 --tasks ioi --device cpu --chunk 20 --threads 4

Use a small positive --chunk on memory-constrained devices. For example, a
single batch of 100 long prompts can require several GB for the logits alone.

One of four GPU workers for the largest size::

    python src/experiments/step_measurements.py --sizes pythia-410m --device cuda:0 --worker 0 --workers 4

Restart with the same command to skip finished checkpoints. Hugging Face
downloads are retained. Use a fresh output directory when changing prompt settings.

Output layout::

    <output>/<size>/<task>/seed<seed>/measurement.json
    <output>/<size>/<task>/seed<seed>/step<step>.json
    <output>/<size>/<task>/seed<seed>/step<step>_P.npy
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import main as runner  # noqa: E402  (applies the token guard; exposes TASK_CLASSES and MODEL_MAP)
from transformer_lens import HookedTransformer  # noqa: E402

from src.measurement_io import prepare_measurements, saved_checkpoint, write_json, write_matrix  # noqa: E402
from src.models.custom_loader import VARIANT_MAP, is_custom_variant, load_by_name  # noqa: E402
from src.patching.matrix import (  # noqa: E402
    _stack_tokens,
    collect_mean_activations,
    compute_patching_matrix,
    get_component_list,
)
from src.spectral.groups import discover_groups  # noqa: E402
from src.spectral.measures import compute_all_measures  # noqa: E402

SIZES = ["pythia-70m", "pythia-160m", "pythia-410m"]
SEEDS = [1234, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # 1234 is the original Pythia release
TASKS = ["sva4", "induction", "ioi", "factual", "docstring"]
WINDOW_STEPS = list(range(1000, 10000, 1000))


def short_name(size: str, seed: int) -> str:
    """Repository short name of one training run."""
    return size if seed == 1234 else f"{size}-seed{seed}"


def load_checkpoint(short: str, step: int, device: str):
    """Load one checkpoint exactly as ``main.run_one_checkpoint`` does."""
    if is_custom_variant(short):
        return load_by_name(short, step=step, device=device)
    return HookedTransformer.from_pretrained(
        runner.MODEL_MAP[short], checkpoint_value=step, device=device
    )


def patching_matrix_chunked(model, task, prompts, mean_acts, chunk: int) -> np.ndarray:
    """``compute_patching_matrix`` (mean ablation) run ``chunk`` prompts at a time.

    Same hooks, metric and float32 arithmetic as the repository function; only the number
    of prompts per forward pass changes, which bounds memory on machines without a large
    GPU. Padding sits after each prompt's last token, so it cannot reach earlier positions.
    """
    device = next(model.parameters()).device
    components = get_component_list(model)
    matrix = np.zeros((len(prompts), len(components)), dtype=np.float32)
    for start in range(0, len(prompts), chunk):
        batch = prompts[start : start + chunk]
        tokens, lengths = _stack_tokens(batch, device)
        with torch.no_grad():
            clean_logits = model(tokens)
        clean = np.zeros(len(batch), dtype=np.float32)
        for m, prompt in enumerate(batch):
            task.set_prompt_idx(start + m)
            clean[m] = task.metric(clean_logits[m : m + 1, : lengths[m]], prompt)
        del clean_logits
        for j, (kind, layer, head) in enumerate(components):
            if kind == "head":
                name = f"blocks.{layer}.attn.hook_z"
                mean = mean_acts[name].to(device)

                def hook(act, hook, _h=head, _m=mean):
                    new = act.clone()
                    new[:, :, _h, :] = _m[0, 0, _h, :]
                    return new
            else:
                name = f"blocks.{layer}.hook_mlp_out"
                mean = mean_acts[name].to(device)

                def hook(act, hook, _m=mean):
                    return _m.expand_as(act)

            with torch.no_grad():
                patched_logits = model.run_with_hooks(tokens, fwd_hooks=[(name, hook)])
            for m, prompt in enumerate(batch):
                task.set_prompt_idx(start + m)
                matrix[start + m, j] = clean[m] - task.metric(
                    patched_logits[m : m + 1, : lengths[m]], prompt
                )
            del patched_logits
    return matrix


def measure_task(
    model, task_name: str, n_prompts: int, prompt_seed: int, scores_only: bool, chunk: int = 0
):
    """Score and, unless ``scores_only``, the patching matrix with its spectral summaries."""
    task = runner.TASK_CLASSES[task_name](
        model, model.tokenizer, n_prompts=n_prompts, seed=prompt_seed
    )
    prompts = task.generate_prompts()
    record = {"performance": float(task.measure_performance(prompts))}
    if scores_only:
        return record, None

    mean_acts = collect_mean_activations(model, prompts, n_samples=min(200, len(prompts)))
    if chunk:
        matrix = patching_matrix_chunked(model, task, prompts[:n_prompts], mean_acts, chunk)
    else:
        matrix = compute_patching_matrix(
            model, task, prompts, mean_acts, M=n_prompts
        )
    groups, _ = discover_groups(matrix)
    spectral = compute_all_measures(matrix, groups=groups)
    record.update(
        erank=spectral.erank,
        s_90=spectral.s_90,
        s_95=spectral.s_95,
        top1_variance=spectral.top1_variance,
        spectral_gap=spectral.spectral_gap,
        participation_ratio=spectral.participation_ratio,
        s_group=spectral.s_group,
        modularity_ratio=spectral.modularity_ratio,
        n_groups=spectral.n_groups,
        singular_values=spectral.singular_values,
    )
    return record, matrix


def release_memory(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device.startswith("mps"):
        torch.mps.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
        choices=SEEDS,
        help="training seeds; 1234 is the original release",
    )
    parser.add_argument("--steps", nargs="+", type=int, default=WINDOW_STEPS)
    parser.add_argument("--tasks", nargs="+", default=TASKS, choices=sorted(runner.TASK_CLASSES))
    parser.add_argument(
        "--M", type=int, default=100, help="prompts per task (the manuscript uses 100)"
    )
    parser.add_argument(
        "--prompt-seed", type=int, default=0, help="prompt generator seed (the manuscript uses 0)"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "step_measurements")
    parser.add_argument(
        "--scores-only", action="store_true", help="task scores without patching matrices"
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=0,
        help="prompts per forward pass; 0 keeps the paper's single batch of M. "
        "Use about 20 on a laptop: one batch of 100 long prompts needs several GB.",
    )
    parser.add_argument(
        "--threads", type=int, default=0, help="CPU threads for torch; 0 keeps the default"
    )
    parser.add_argument("--worker", type=int, default=0, help="index of this worker")
    parser.add_argument(
        "--workers", type=int, default=1, help="number of workers sharing the checkpoint list"
    )
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("Require 0 <= --worker < --workers")
    if args.M <= 0 or args.chunk < 0 or args.threads < 0:
        parser.error("--M must be positive and --chunk and --threads must be nonnegative")
    if args.threads:
        torch.set_num_threads(args.threads)

    # Assign each run to one worker, keeping all of its checkpoints together.
    runs = [(size, seed) for size in args.sizes for seed in args.seeds]
    runs = [run for index, run in enumerate(runs) if index % args.workers == args.worker]
    jobs = [(size, seed, step) for size, seed in runs for step in args.steps]
    if not runs:
        parser.error("This worker has no runs. Reduce --workers or change --worker.")
    for size, seed in runs:
        short = short_name(size, seed)
        model_name = VARIANT_MAP[short][0] if is_custom_variant(short) else runner.MODEL_MAP[short]
        for task in args.tasks:
            directory = args.output / size / task / f"seed{seed}"
            try:
                prepare_measurements(directory, model_name, task, args.M, args.prompt_seed, "mean")
            except ValueError as error:
                parser.error(str(error))
    write_json(
        args.output / f"environment_worker{args.worker}.json",
        {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": args.device,
            "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        },
    )
    log_path = args.output / f"log_worker{args.worker}.jsonl"
    print(
        f"{len(jobs)} checkpoints x {len(args.tasks)} tasks on {args.device} -> {args.output}",
        flush=True,
    )

    completed = 0
    for number, (size, seed, step) in enumerate(jobs, start=1):
        short = short_name(size, seed)
        targets = {task: args.output / size / task / f"seed{seed}" for task in args.tasks}
        todo = [
            task
            for task in args.tasks
            if saved_checkpoint(targets[task], step, args.scores_only) is None
        ]
        if not todo:
            completed += 1
            continue

        started = time.time()
        entry = {"size": size, "seed": seed, "step": step, "tasks": todo}
        try:
            model = load_checkpoint(short, step, args.device)
            entry["load_seconds"] = round(time.time() - started, 2)
            for task in todo:
                task_started = time.time()
                record, matrix = measure_task(
                    model, task, args.M, args.prompt_seed, args.scores_only, args.chunk
                )
                record = {"step": step, **record, "elapsed": time.time() - task_started}
                write_json(targets[task] / f"step{step}.json", record)
                if matrix is not None:
                    write_matrix(targets[task] / f"step{step}_P.npy", matrix)
            del model
            release_memory(args.device)
            completed += 1
            entry["status"] = "ok"
        except Exception as error:  # broken public checkpoints exist; record and continue
            entry["status"] = f"failed: {type(error).__name__}: {error}"
        entry["seconds"] = round(time.time() - started, 2)
        with log_path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        print(
            f"[{number}/{len(jobs)}] {short} step {step}: {entry['status']} ({entry['seconds']:.0f}s)",
            flush=True,
        )

    if not completed:
        raise SystemExit(f"No checkpoints completed. See {log_path} for details.")


if __name__ == "__main__":
    main()
