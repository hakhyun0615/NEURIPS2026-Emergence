# Saved measurements

A **run** is one model size and training seed. A **trajectory** follows one
task in one run across checkpoints. The primary sample contains 140 complete Pythia
trajectories across 29 runs, out of 150 possible trajectories. The 34-point
grid samples steps 1,000 through 9,000 every 1,000 steps. The 25-point grid
omits those nine observations.

The 24 runs with all five tasks supply 120 targets. Each target can use the
components selected for any of four other tasks in its run, giving 480
ordered pairs. Reversing a pair changes the evaluation prompts.

| Files | Contents | Analysis |
|---|---|---|
| [trajectories.json](trajectories.json) | Task scores and effective ranks at the 34 checkpoints, with the step of the first 10% drop of each complete trajectory. The ten incomplete trajectories hold the checkpoints of their first records | [Matching points](../src/analysis/matched_points.py) |
| [pilot/](pilot/) | Three-run pilot, component norms and repeated-cue tests | [Pilot controls](../src/analysis/pilot_controls_analysis.py) |
| [cross_task_ablation/](cross_task_ablation/) | Intervention records of the first implementation at seven checkpoints, with the selection steps it used, and the scores against which the landmark scores are checked | [Selection rules](../src/analysis/landmarks.py) · [Measurement](../src/experiments/cross_task_ablation.py) |
| [landmark_selections/](landmark_selections/) | Selections at the lowest rank (`bottom`), halfway down (`half`) and at the first entry into the lowest tenth of the rank range (`low`), with intervention scores and controls | [Selection rules](../src/analysis/landmarks.py) · [Controls](../src/analysis/selection_controls.py) |
| [common_steps/](common_steps/) | Final-step scores for the selections that all five tasks of a complete run make at the same checkpoint, for each of the 34 checkpoints | [Common checkpoints](../src/analysis/common_steps.py) |
| [coverage/](coverage/) | Recovered observations and their sources for the separate 30-run comparison | [Coverage](../src/analysis/grid_coverage.py) |
| [diagnostics/](diagnostics/) | Ranks and singular-vector statistics derived from 4,760 effect matrices, one for every checkpoint of the 140 primary trajectories, ranks of the head and MLP columns and of the matrix without the early MLPs, the late MLPs or one head per early layer, the components with the largest columns at each checkpoint, the step of the first 10% drop with groups of columns or one column per layer left out, the ranks recomputed with the column directions or the column norms of initialization, and the effects of each trajectory’s largest head and MLP from its highest score to the final checkpoint. Two further spectral summaries are in `summaries.csv` | [Column scaling](../src/analysis/rank_diagnostics.py) · [Column groups](../src/analysis/column_groups.py) · [Head entry](../src/analysis/head_entry.py) · [Norms and directions](../src/analysis/norm_split.py) · [After the highest score](../src/analysis/after_top.py) · [Layer omissions](../src/analysis/layer_omissions.py) |
| [early_mlp/](early_mlp/) | For all 30 runs and 34 checkpoints: weight distances, transplants of early MLPs into the final model, similarity of their outputs and text loss by context length | [Early MLPs](../src/analysis/early_mlps.py) · [Measurement](../src/experiments/early_mlp_completion.py) |
| [prompt_batches/](prompt_batches/) | Ranks and scores of the three runs of seed 1234 on three prompt batches, with the prompts and the pinned checkpoint revisions | [Prompt batches](../src/analysis/prompt_batches.py) |

Three analyses add no data files. The [matching points](../src/analysis/matched_points.py),
with their spread across the tasks of a run, and the
[rank change at the behavioral midpoint](../src/analysis/midpoint_change.py)
use the saved curves, and the [contrasts by component type](../src/analysis/component_types.py)
use the selections and scores in [landmark_selections/](landmark_selections/).

The analysis scripts recompute event times and contrasts from saved
measurements. Files named `summary.json` contain derived results. Run `make check`
from the repository root to recompute them. This directory excludes model weights
and the full prompt-by-component matrices.
