# Internal Before Behavior?

**Comparing Language Model Training Dynamics Across Tasks**

[Read the paper](../paper.pdf) · [Individual trajectories](figures/trajectories.pdf)

The files here build the 34-checkpoint manuscript. The numerical checks use
[primary_curves.json](evidence/primary_curves.json) to recompute the matching
points in Section 4.1 and the early declines and the 10% drop in
Appendix D, including the number of complete runs in which the drop has come
on all five tasks before the first score reaches its midpoint. Bottom is the
first checkpoint with the lowest rank and Top the first with the highest score.

## Build

From this directory, use Python 3.12, Make and TeX Live with `latexmk`.

```sh
make check test
make
```

The build runs offline and writes `build/main.pdf`. The tracked figures,
tables and evidence are sufficient. Running `latexmk -pdf main.tex` directly
also checks the numerical record through `.latexmkrc`.

| Path | Purpose |
|---|---|
| [main.tex](main.tex) and [refs.bib](refs.bib) | Document order and bibliography |
| [sections/](sections/) and [appendix/](sections/appendix/) | Main text and appendix chapters |
| [figures/](figures/) and [tables/](tables/) | Seven numbered figures, all in the main text, 30 tables, result macros and the three-page trajectory plots |
| [style/](style/) | NeurIPS style file and table formatting |
| [evidence/](evidence/) | Numerical inputs for the manuscript |
| [tools/](tools/) | Generators, checks, tests and the reviewed numerical record |

## Regenerate the figures and computed tables

Use a working copy of this directory. The generators use `kpsewhich` to locate
Nimbus Roman and Standard Symbols in TeX Live. The distributed figures were
rendered with TeX Live 2026.

```sh
python3 -m pip install reportlab==5.2.0
make regenerate
```

The overview links an intervention matrix (`matrix_example.json`) to the
two training curves (`primary_curves.json`). Panel B shows an excerpt of
an Induction prompt and its scoring rule. The first `planet` is followed
by `Past`, so `Past` is the target when `planet` repeats. We subtract
the mean logit over the vocabulary `V` from the target logit. In panel C,
the left axis shows the Internal Score (effective rank) and the right
axis shows the Behavioral Score averaged over all 100 prompts at each
checkpoint. We scale each curve independently from 0 to 1 over training.
A higher Internal Score means more diverse intervention effects and need
not imply better task performance.

The excerpt uses tokens 7, 8 and 50 of the 16th clean prompt from
`InductionTask.generate_prompts()` in `src/data/induction.py`. The Pythia
tokenizer maps IDs 8859 and 20840 to ` planet` and ` Past`. The
[saved evidence](evidence/example_logits.json) records the inputs needed
to reproduce the prompt batch and check the original mean against a
float32 CPU replay.

Check the saved example with the Python standard library. To repeat the
forward passes, use NumPy, PyTorch and Transformers. Supply the original
config.json and pytorch_model.bin for EleutherAI/pythia-160m-seed7 at
the revision recorded in the JSON file.

```sh
python3 -B tools/replay_example.py --check
python3 -B tools/replay_example.py --checkpoint /path/to/local/checkpoint
```

The timing and layer plots use `primary_curves.json` and `primary_sets.json`.
Figures 3 to 7 follow the questions of Sections 4 and 5 and share the drawing
parts in `tools/plot_parts.py`. Figure 3 (`make_early_fall.py`) and Figure 4
(`make_omission.py`) use `column_groups.json`, which holds the curves for every model
size, Figure 5 (`make_midpoint.py`) `midpoint_change.json`, Figure 6
(`make_selection.py`) `head_entry.json` and Figure 7
(`make_own_components.py`) `common_steps.json`.
The generated tables and rounded values in the text
come from the same evidence through `tools/make_tables.py`. The remaining
static timing tables are included as TeX.

Figure 2 combines [all runs](figures/timing.pdf) with the same observations
[grouped by parameter count](figures/timing_sizes.pdf). We scale each rank and
score curve separately to its observed range. The lines and bands give the
median and interquartile range at each step. Tables 3 and 4 give the start,
middle and end of the fall in rank and of the rise in score
([curve_points.py](tools/curve_points.py)). The
[trajectory plots](figures/trajectories.pdf) show every trajectory on its
original scales.

## Review numerical changes

`make check` follows the TeX inputs, checks numerical claims against the
evidence, and recomputes the generated result tables in memory. The reviewed
[lock file](tools/numbers.lock.json) records numerical tokens, table rows,
macro definitions and references, source dependencies and hashes of the
evidence, generators and figures. The normal build reads this file.

After reviewing a scientific change, run `python3 -B tools/verify_numbers.py --record`,
inspect the lock diff and rerun `make check test`. A wording change can still
alter the meaning of a comparison without changing its numbers.

For checks against the saved measurements, run `make check` from the repository root.
