# Internal Before Behavior? Comparing Language Model Training Dynamics Across Tasks

**Hak Hyun Kim · Yash Raj · Soroush Vosoughi**<br>
Dartmouth College · NeurIPS 2026

[Paper](paper/paper.pdf) · [OpenReview](https://openreview.net/forum?id=Y0OKwBDt0b) · [Poster](paper/poster.pdf) · [Measurements](results/) · [BibTeX](paper/CITATION.bib)

**When a language model improves at different tasks at different times, which
internal changes do those tasks share?**

We follow five tasks at the same checkpoints in Pythia. For each task we
obtain two curves. **Behavioral dynamics** describe how the task score
changes during training. To track **internal dynamics**, we replace the
output of one attention head or MLP at a time by its mean. We use the
effective rank of the resulting matrix as the **Internal Score**. A higher
rank indicates more diverse patterns of intervention effects and need not
imply better performance.

Rank fell early on all five tasks. The start, middle and end of its fall each
came before those of the score's rise in at least **131 of 140** trajectories.
In the 24 runs with all five tasks, we then compared rank
changes over the interval in which each score reached its midpoint. On
average, the corresponding rank fell by **22%** of its range while the
other four ranks rose by **9%**. The contrast was strongest for pattern
completion. The early fall came from a few MLPs in early layers, whose
effects grew much larger than the rest. The tasks first selected these same
MLPs. Between steps 512 and 2,000 attention heads entered the selections, in
different layers for different tasks. For selections from step 1,000 on, replacing
components unique to a task lowered its final score more on average than
replacing those unique to another task. We found no clear advantage through
step 512.

![Past follows the first planet, so Past is the target when planet repeats. The prompt score subtracts the vocabulary mean from the logit of Past. The left axis shows the Internal Score (effective rank). The right axis shows the Behavioral Score averaged over prompts. Each curve is scaled independently from 0 to 1.](paper/assets/overview.png)

## Reproduce the results

Use Python 3.12 from the repository root. The saved measurements require only
NumPy and run on CPU without model downloads.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce
make verify
```

`make reproduce` runs every analysis on the saved measurements and prints its
tables. `make verify` checks the results against the numbers in the paper. Run
`make test` for the regression tests. See [src/README.md](src/README.md) for
the code and for GPU measurements.

## Comparing five tasks

We evaluate 100 prompts per task and checkpoint. Each column of the effect
matrix measures the score change after replacing one attention head or one
whole MLP output by its mean. Pythia-160M has 12 layers with 12 heads and one
MLP each, giving 156 columns. Effective rank summarizes the whole matrix.
Column norms rank the individual components.

### Does rank fall before the scores rise?

The [full sample](paper/source/figures/trajectories.pdf)
contains 140 complete trajectories from 29 runs. At step 64, rank was below
its initial mean in 139 trajectories. At step 128 it was lower in all 140.

We compare the fall of the rank with the rise of the score at matching points.
Start and middle are the first crossings of 10% and 50% of the change from the
initial mean. The end is the extreme itself, the lowest rank (Bottom) and the
highest score (Top).

| Trajectories in which rank comes first | Start | Middle | End |
|---|---:|---:|---:|
| SVA | 27/27 | 27/27 | 25/27 |
| Induction | 29/29 | 27/29 | 24/29 |
| IOI | 25/29 | 27/29 | 29/29 |
| Factual | 29/29 | 29/29 | 29/29 |
| Docstring | 26/26 | 26/26 | 24/26 |
| **All tasks** | **136/140** | **136/140** | **131/140** |

At the start and the middle, 5 and 7 trajectories have both points in one
checkpoint interval, and their order depends on interpolation. In 5
trajectories the lowest rank and the highest score fall on the same checkpoint.
The rank curves of other tasks in the same run
lead as often, in 458, 472 and 459 of 480 comparisons, so the fall is a change
that the tasks share. On four of the five tasks nearly all of the score’s rise
follows the lowest rank. At least nine tenths of the rise comes after Bottom in
101 of their 111 trajectories. Induction is the exception, with a median of
14%, because its rank is lowest while its score is still rising.

Within a run the five ranks also start to fall close together. In the 24
complete runs, the latest of the five starts comes a median 2.6 times as many
steps into training as the earliest. For the five scores this factor is 42,
and the ranks lie closer together in all 24 runs. At the middle they do so in
22 runs and at the end in 18, where the difference is no longer clear. Run
`python -m src.analysis.matched_points` to check these counts.

The fall is the growth of one direction on the early MLPs, whose share of the
squared singular values rises from 45% to 73% by step 64. Without the early
MLP columns, the median decline at step 64 is 10.8% instead of 26.5%, and rank
first drops 10% below its initial mean at a later checkpoint in 96 of the 140
trajectories. Leaving out the late MLPs, or as many attention heads from the
same early layers, changes little (28.6% and 26.6%). After scaling every
column to unit norm, rank drops 10% by step 512 in 52 trajectories, none of
them for Induction or Factual. Run `python -m src.analysis.column_groups` to
check the declines without groups of columns.

Most of the fall comes from the column norms. With the column directions of
initialization and the norms of each checkpoint, rank falls by a median 18.7%
at step 64, against 26.5% in the data, and still drops 10% by step 512 in all
140 trajectories. With the norms of initialization and the directions of each
checkpoint it falls by 6.0% and drops 10% in 88. The early MLPs hold a median
65% of the squared column norms at initialization and 78% at step 64. Run
`python -m src.analysis.norm_split` to check these numbers.

After step 512 the effects spread from the early MLPs to other columns, among
them the attention heads, and the rank rises again. The early MLPs’ share of
the squared column norms falls from 80% at step 512 to 54% at step 2,000.

The early MLPs are not
finished at that time. At
step 128 their weights have covered 0.1% of the way to their final values, and
the model’s loss without context is at its lowest, as expected while a network
fits token frequencies.

### Which rank changes most as a score crosses its midpoint?

In the checkpoint interval in which a task’s score first reaches its midpoint,
we compare the change of the task’s own rank curve with the change of the
other four tasks’ rank curves in the same run. Changes are percentages of each
curve’s range.

| Target task | Own rank curve | Other tasks’ curves | Own minus others [95% interval] |
|---|---:|---:|---:|
| SVA | −20% | +10% | −29 [−37, −22] |
| Induction | −61% | +25% | −85 [−93, −76] |
| IOI | −10% | −1% | −9 [−15, −4] |
| Factual | −3% | +9% | −12 [−16, −8] |
| Docstring | −16% | +3% | −19 [−25, −13] |
| All five tasks | −22% | +9% | −31 [−33, −28] |

The task’s own rank falls in 105 of 120 cases, and one interval earlier the
pooled difference is +2 points [−2, +6]. Two controls qualify the result. For
Induction the own rank also falls 23 points more than the others two intervals
earlier, before its score moves, and for Docstring and Factual the difference
is already present one interval earlier. With unit-norm columns the difference
at the midpoint remains for Induction (−52 points) and Factual (−15), vanishes
for IOI and Docstring and reverses for SVA, and Induction’s earlier difference
disappears. No task shows a fall of its own rank that precedes the rise of its
score and survives the rescaling. Over all 25 pairs of tasks, the own rank
falls most in every row but that of Factual, during whose interval the rank
of SVA falls more. Run `python -m src.analysis.midpoint_change` to
check these numbers.

### Which components do the tasks rely on?

For each task and checkpoint we select the components with the largest column
norms, one, three and ten at the three model sizes.

**Early in training the tasks select the same MLPs.** At step 128 every
selection at every size contains the first MLP, and none contains an attention
head. When each task selects at Bottom, the checkpoint with its lowest rank,
both tasks of 236 of the 480 ordered pairs select the same set. Replacing
either whole set substantially lowers the target’s final score. The mean
difference is +0.00 [−0.01, +0.01] over 232 pairs with different sets.
These replacements do not isolate the effects of the shared MLPs.

**The selections separate between steps 512 and 2,000.** The overlap of two
tasks’ selections in a run, the components in both as a share of those in
either, falls from 0.84 to 0.31 at 160M, from 0.65 to 0.37 at 410M and from 1
to 0.75 at 70M. In these steps attention heads enter the selections. In the
160M and 410M models no selection contains a head through step 128. A head
enters in 85 of 92 trajectories, first appearing between steps 512 and 2,000
in 76 of them. For Induction the first head enters at step 512 or 1,000 in 18
of 19 trajectories. On other tasks heads often enter around this time even
though scores typically rise later. At the final checkpoint the overlap is
0.63 at 160M and 0.30 at 410M.

**The tasks select heads in different layers.** At 160M, 87% of Induction’s
selected heads lie in layers 4 and 5 of 12 and 84% of SVA’s in layers 11 and
12, while Factual selects almost no heads. Across steps 1,000–9,000 the
first MLP appears in 827 of 828 selections at 160M and 410M. At 70M the
budget is a single component. Run `python -m src.analysis.head_entry` to
check these counts.

**Does a task depend more on its own components?** We let all five tasks of a
run select at the same checkpoint, for each of the 34 checkpoints. In the final model we then replaced only the components unique to each
of two selections and left the shared ones active.

| Selections made | Ordered pairs | Own minus other [95% interval] | Pairs with Induction | Other pairs | Held-out prompts |
|---|---:|---:|---:|---:|---:|
| Through step 512 | 2,102 | −0.04 [−0.10, +0.02] | −0.11 [−0.25, −0.01] | +0.00 [−0.05, +0.05] | −0.01 [−0.04, +0.03] |
| From step 1,000 on | 7,808 | +0.44 [+0.38, +0.52] | +0.54 [+0.45, +0.66] | +0.38 [+0.28, +0.50] | +0.41 [+0.36, +0.45] |

From step 1,000 on the advantage holds at each model size and when the
pairs of any one task are left out. It grows with the selection step, from
+0.14 at step 1,000 to +0.65 at the final checkpoint. By target it is largest
for Induction and SVA and smallest for Docstring, and every target's interval
lies above zero. Run `python -m src.analysis.common_steps` to check these
numbers.

Selections at the landmarks of the rank show less. With the selections at
Bottom, the difference comes mainly from the pairs in which one of the two
tasks is Induction. All of these pairs have an attention head among the unique
components.

| Unique components | Ordered pairs | Own minus other [95% interval] |
|---|---:|---:|
| All pairs, selection at Bottom | 232 | +0.12 [+0.04, +0.19] |
| Pairs with Induction | 112 | +0.24 [+0.16, +0.32] |
| Other pairs, only whole MLPs differ | 86 | +0.02 [−0.05, +0.07] |
| Other pairs, an attention head differs | 34 | −0.01 [−0.24, +0.16] |
| All pairs, selection halfway down (only MLPs) | 156 | −0.01 [−0.06, +0.05] |

Of the 39 heads selected at Bottom, 31 belong to Induction’s selections. This
follows from the time of the selection more than from the task. Induction’s
rank is lowest at step 1,000 in 22 of the 24 runs, and the other tasks’
selections are made before step 512 in 80 of 96 cases. In 98 of the 112 pairs
with Induction, only Induction’s selection adds a head, and it was made at a
later checkpoint than the other one. The contrast for pairs with Induction is
+0.30 at 160M and +0.17 at 410M. At 70M all tasks select the same MLP. With
Bottom defined as the first entry into the lowest tenth of the rank range,
the contrast is +0.14 over 224 pairs.

## Explore the repository

[paper/](paper/) contains the paper and the poster, [results/](results/)
holds the saved measurements, and [src/](src/) contains the code and
tests. Run `make paper` to compile the paper.

| Goal | Resources |
|---|---|
| Inspect the data | [Data index](results/README.md) · [Analysis scripts](src/analysis/) |
| Measure new checkpoints | [Runner](src/main.py) · [Model and intervention code](src/) · [GPU instructions](src/README.md#measure-a-checkpoint) |
| Rebuild the paper | [LaTeX, figures and verification](paper/source/) |
| Present the results | [Poster](paper/poster.pdf) · [Speaker notes](paper/poster-notes.md) |

## Citation and license

Please cite the [conference paper](https://openreview.net/forum?id=Y0OKwBDt0b)
using [BibTeX](paper/CITATION.bib) or [CITATION.cff](CITATION.cff).
The [MIT license](LICENSE) covers the code, with no separate license for the
derived measurements.
