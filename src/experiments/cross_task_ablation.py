"""Cross-task joint ablation: do the components selected for one task matter for another?

For each task of a run, the script selects the components with the largest patching-matrix
column norms near the internal threshold. It does so for every run of every size (three
sizes x ten training seeds x five tasks) and then removes each task's set on every task,
which gives a five-by-five source-by-target table of relative score decreases per run and
evaluation checkpoint. The diagonal holds the own-task cells.

Selection: at the released checkpoint nearest the native-grid internal threshold,
take the top ``floor(2.5%)`` of components by column norm of the mean-ablation patching
matrix: 1, 3 and 10 components at 70M, 160M and 410M. The checkpoint per run and task comes
from ``--spec``, which is derived from the saved trajectories with the original function.

Conditions measured on each target task B at each evaluation checkpoint:

* ``full[A]``: the whole set selected for source task A (A = B is the own-task cell);
* ``unique[A]``: for A != B, the components selected for A but not for B (``source_only``)
  and the equally many selected for B but not for A (``target_only``);
* ``control``: random sets with the same numbers of heads and MLP blocks as B's own set,
  drawn outside B's own set.

Every value is the mean task score with the listed components replaced by their means over
the target task's own prompts. Relative decrease is (clean - ablated) / |clean|.

New outputs only. Saved files are read, never modified.

Example (one of four GPU workers)::

    python src/experiments/cross_task_ablation.py \
        --spec results/cross_task_ablation/selection_spec.json --device cuda:0 --worker 0 --workers 4 --output outputs/cross-task

Restart with the same settings to skip completed checkpoints. Hugging Face downloads are retained.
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
from src.experiments.step_measurements import (  # noqa: E402
    SEEDS,
    SIZES,
    TASKS,
    load_checkpoint,
    patching_matrix_chunked,
    release_memory,
    short_name,
)
from src.measurement_io import write_json  # noqa: E402
from src.patching.matrix import (  # noqa: E402
    _stack_tokens,
    collect_mean_activations,
    compute_patching_matrix,
    get_component_list,
)

EVAL_STEPS = [10000, 20000, 40000, 60000, 80000, 100000, 120000, 143000]
TOP_FRACTION = 0.025


def key(components) -> tuple:
    """Order-free identity of a component set."""
    return tuple(sorted((kind, int(layer), int(head)) for kind, layer, head in components))


def ablated_scores(model, task, prompts, mean_acts, components, chunk: int) -> np.ndarray:
    """Per-prompt task score with every listed component replaced by its mean.

    Replace a head's ``hook_z`` slice or a block's whole ``hook_mlp_out`` at all
    positions. Prompts run ``chunk`` at a time, and
    padding sits after each prompt's last token, so it cannot reach the scored position.
    """
    device = next(model.parameters()).device
    hooks = []
    for kind, layer, head in components:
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

        hooks.append((name, hook))

    scores = np.zeros(len(prompts), dtype=np.float64)
    for start in range(0, len(prompts), chunk):
        batch = prompts[start : start + chunk]
        tokens, lengths = _stack_tokens(batch, device)
        with torch.no_grad():
            logits = model.run_with_hooks(tokens, fwd_hooks=hooks) if hooks else model(tokens)
        for m, prompt in enumerate(batch):
            task.set_prompt_idx(start + m)
            scores[start + m] = task.metric(logits[m : m + 1, : lengths[m]], prompt)
        del logits
    return scores


def select_components(model, task_name: str, n_prompts: int, prompt_seed: int, chunk: int):
    """Top ``floor(2.5%)`` components by column norm."""
    task = runner.TASK_CLASSES[task_name](
        model, model.tokenizer, n_prompts=n_prompts, seed=prompt_seed
    )
    prompts = task.generate_prompts()
    mean_acts = collect_mean_activations(model, prompts, n_samples=min(200, len(prompts)))
    if chunk and chunk < n_prompts:
        matrix = patching_matrix_chunked(model, task, prompts[:n_prompts], mean_acts, chunk)
    else:
        matrix = compute_patching_matrix(model, task, prompts, mean_acts, M=n_prompts)
    components = get_component_list(model)
    norms = np.linalg.norm(matrix, axis=0)
    n_top = max(1, int(len(components) * TOP_FRACTION))
    order = np.argsort(norms)[-n_top:]
    return [list(components[i]) for i in order], [float(norms[i]) for i in order], len(components)


def draw_controls(inventory, own, draws: int, rng) -> list:
    """Random sets with the head and MLP counts of ``own``, drawn outside ``own``."""
    own_set = set(key(own))
    pools = {
        kind: [c for c in inventory if c[0] == kind and (c[0], int(c[1]), int(c[2])) not in own_set]
        for kind in ("head", "mlp")
    }
    counts = {kind: sum(1 for c in own if c[0] == kind) for kind in ("head", "mlp")}
    sets = []
    for _ in range(draws):
        chosen = []
        for kind in ("head", "mlp"):
            if counts[kind] > len(pools[kind]):
                raise ValueError(f"{kind} pool {len(pools[kind])} is smaller than {counts[kind]}")
            index = rng.choice(len(pools[kind]), size=counts[kind], replace=False)
            chosen += [list(pools[kind][i]) for i in sorted(index)]
        sets.append(chosen)
    return sets


def evaluate_target(model, target, sets, controls, args) -> dict:
    """Score each distinct component set once on the target prompts."""
    task = runner.TASK_CLASSES[target](
        model, model.tokenizer, n_prompts=args.M, seed=args.prompt_seed
    )
    prompts = task.generate_prompts()
    mean_acts = collect_mean_activations(model, prompts, n_samples=min(200, len(prompts)))
    use = prompts[: args.M]
    cache = {}

    def score(components) -> float:
        k = key(components)
        if k not in cache:
            cache[k] = float(
                ablated_scores(model, task, use, mean_acts, components, args.chunk).mean()
            )
        return cache[k]

    cell = {"clean": score([]), "full": {}, "unique": {}, "control": []}
    own = set(key(sets[target]))
    for source in TASKS:
        cell["full"][source] = score(sets[source])
        if source == target:
            continue
        other = set(key(sets[source]))
        source_only, target_only = sorted(other - own), sorted(own - other)
        cell["unique"][source] = {
            "k": len(source_only),
            "source_only": score(source_only) if source_only else None,
            "target_only": score(target_only) if target_only else None,
        }
    cell["control"] = [score(draw) for draw in controls]
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--spec", type=Path, required=True, help="selection checkpoints per run and task"
    )
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
        choices=SEEDS,
        help="training seeds; 1234 is the original release",
    )
    parser.add_argument("--eval-steps", nargs="+", type=int, default=EVAL_STEPS)
    parser.add_argument(
        "--M", type=int, default=100, help="prompts per task (the manuscript uses 100)"
    )
    parser.add_argument(
        "--prompt-seed", type=int, default=0, help="prompt generator seed (the manuscript uses 0)"
    )
    parser.add_argument("--draws", type=int, default=5, help="matched random sets per target task")
    parser.add_argument("--control-seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=50, help="prompts per forward pass")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "cross_task_ablation")
    parser.add_argument(
        "--threads", type=int, default=0, help="CPU threads for torch; 0 keeps the default"
    )
    parser.add_argument("--worker", type=int, default=0, help="index of this worker")
    parser.add_argument(
        "--workers", type=int, default=1, help="number of workers sharing the run list"
    )
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("Require 0 <= --worker < --workers")
    if min(args.M, args.draws, args.chunk) <= 0 or min(args.threads, args.control_seed) < 0:
        parser.error(
            "--M, --draws and --chunk must be positive. --threads and --control-seed must be nonnegative."
        )
    if args.threads:
        torch.set_num_threads(args.threads)

    spec = json.loads(args.spec.read_text())
    # Seeds outer, sizes inner, so every worker receives a mix of model sizes.
    runs = [(size, seed) for seed in args.seeds for size in args.sizes]
    runs = [run for index, run in enumerate(runs) if index % args.workers == args.worker]
    if not runs:
        parser.error("This worker has no runs. Reduce --workers or change --worker.")
    plans = []
    for size, seed in runs:
        plan = spec.get(f"{size}/seed{seed}", {})
        missing = [task for task in TASKS if "comp_step" not in plan.get(task, {})]
        if missing:
            parser.error(f"{size}/seed{seed}: no selection checkpoint for {missing}")
        path = args.output / size / f"seed{seed}.json"
        config = {
            "size": size,
            "seed": seed,
            "M": args.M,
            "prompt_seed": args.prompt_seed,
            "top_fraction": TOP_FRACTION,
            "control_seed": args.control_seed,
            "draws": args.draws,
            "selection_steps": {task: plan[task]["comp_step"] for task in TASKS},
        }
        if path.is_file():
            record = json.loads(path.read_text())
            if any(record.get(k) != v for k, v in config.items()):
                parser.error(
                    f"Cannot verify matching settings in {path}. Choose a new output directory."
                )
        else:
            record = {**config, "selection": {}, "controls": {}, "evaluations": {}}

        plans.append((size, seed, plan, path, record))

    args.output.mkdir(parents=True, exist_ok=True)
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

    def log(entry: dict) -> None:
        with log_path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)

    completed = 0
    for size, seed, plan, path, record in plans:
        short = short_name(size, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Selection: one load per distinct selection checkpoint of this run.
        for step in sorted({plan[task]["comp_step"] for task in TASKS}):
            todo = [
                task
                for task in TASKS
                if plan[task]["comp_step"] == step and task not in record["selection"]
            ]
            if not todo:
                continue
            started = time.time()
            model = load_checkpoint(short, step, args.device)
            for task in todo:
                components, norms, n_all = select_components(
                    model, task, args.M, args.prompt_seed, args.chunk
                )
                published = plan[task].get("published_top")
                record["selection"][task] = {
                    "comp_step": step,
                    "components": components,
                    "column_norms": norms,
                    "matches_published": None
                    if published is None
                    else key(components) == key(published),
                }
                record["n_components"] = n_all
            del model
            release_memory(args.device)
            write_json(path, record)
            log(
                {
                    "run": short,
                    "phase": "selection",
                    "step": step,
                    "tasks": todo,
                    "seconds": round(time.time() - started, 1),
                }
            )

        sets = {task: record["selection"][task]["components"] for task in TASKS}

        for step in args.eval_steps:
            if str(step) in record["evaluations"]:
                continue
            started = time.time()
            try:
                model = load_checkpoint(short, step, args.device)
            except Exception as error:  # broken public checkpoints exist; record and continue
                log(
                    {
                        "run": short,
                        "phase": "evaluation",
                        "step": step,
                        "status": f"failed: {type(error).__name__}: {error}",
                    }
                )
                continue
            inventory = get_component_list(model)
            if not record["controls"]:
                for index, task in enumerate(TASKS):
                    rng = np.random.default_rng([args.control_seed, SIZES.index(size), seed, index])
                    record["controls"][task] = draw_controls(inventory, sets[task], args.draws, rng)

            cells = {}
            for target in TASKS:
                cell = evaluate_target(model, target, sets, record["controls"][target], args)
                published = plan[target].get("published_selected", {}).get(str(step))
                if published is not None:
                    cell["published"] = published
                cells[target] = cell
            del model
            release_memory(args.device)
            record["evaluations"][str(step)] = cells
            write_json(path, record)
            log(
                {
                    "run": short,
                    "phase": "evaluation",
                    "step": step,
                    "status": "ok",
                    "seconds": round(time.time() - started, 1),
                }
            )

        count = sum(str(step) in record["evaluations"] for step in args.eval_steps)
        if not count:
            log({"run": short, "phase": "evaluation", "status": "no evaluations completed"})
            continue
        completed += count

        # Agreement with the saved own-task values, where they exist.
        matches = [
            v["matches_published"]
            for v in record["selection"].values()
            if v["matches_published"] is not None
        ]
        gaps = []
        for cells in record["evaluations"].values():
            for target, cell in cells.items():
                if "published" in cell and record["selection"][target]["matches_published"]:
                    gaps.append(abs(cell["clean"] - cell["published"]["clean"]))
                    gaps.append(abs(cell["full"][target] - cell["published"]["ablated"]))
        log(
            {
                "run": short,
                "phase": "done",
                "selection_matches_published": f"{sum(matches)}/{len(matches)}",
                "max_abs_difference_from_published": max(gaps) if gaps else None,
                "n_compared": len(gaps),
            }
        )

    if not completed:
        raise SystemExit(f"No evaluation checkpoints completed. See {log_path} for details.")


if __name__ == "__main__":
    main()
