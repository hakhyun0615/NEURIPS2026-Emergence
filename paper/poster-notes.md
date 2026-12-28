# Internal Before Behavior?

## In 30 seconds

Does an early change inside a language model tell us which task will improve? We followed five tasks through the same training runs. The internal score fell first and the task score rose later. This held at the start of the two changes in 136 of 140 cases, at the middle in 136 and at the end in 131. It held just as often when we gave each task another task’s internal curve. So the early change is one that the tasks share, and it follows the early MLPs. The tasks differ later, when they start to select different attention heads.

## Full walk-through (three to four minutes)

### 1. The gap

Earlier studies by Olsson et al. and Nanda et al. traced individual mechanisms during training. Here we ask what the timing of an internal change tells us across five tasks.

### 2. What we measured

We studied three Pythia model sizes with ten training seeds each. We had 34 checkpoints for 140 task trajectories across 29 runs. In 24 of those runs, we had all five tasks.

The behavioral score averages 100 prompts. To measure internal change, we replace one part’s output at a time with its mean and record how each prompt’s score changes.

In the 160M model, each of 12 Transformer layers has 12 attention heads and one MLP. We give each head and each whole MLP one column. That makes 156 columns. The effective rank of this table is our internal score. A lower rank means fewer patterns account for most of the changes.

### 3. Did internals change first?

The green curve shows the internal score and the dashed curve shows behavior. We mark the same three points on both curves. The start is 10% of the way from the baseline to the extreme and the middle is 50%. The end is the extreme itself, so the bottom of the green curve and the top of the dashed one. The dots under each chart show the median step of each point.

The internal score came first at the start in 136 of 140 cases, at the middle in 136 of 140 and at the end in 131 of 140. All three orders held in 126 of 140 cases.

### 4. Is the lead task-specific?

In the 24 complete runs, we gave every task a different task’s internal curve from the same run. With their own curves, the internal score led at the start in 117 of 120 cases, at the middle in 117 of 120 and at the end in 111 of 120. After the swap the counts were 111 to 117, 118 and 111 to 118. The lead is as common with the wrong pairing, so the order alone does not point to a task.

### 5. Do tasks share the parts?

We picked parts twice, once at the bottom of the internal score and once halfway down. The green blocks show the MLPs that all five tasks picked at the bottom. Two tasks picked identical sets in 236 of 480 comparisons at the bottom and 324 halfway down.

We tested both selections at the final step. Replacing whole sets hurt a task equally, whether the set was its own or another task’s, because both contain the same early MLPs. Then we left the shared parts active and replaced only the parts that differ. At the bottom a task’s own parts mattered more, by +0.12. This comes mainly from the pairs with Induction, where the gap is +0.24. In the other pairs it is +0.01.

### 6. Why is the drop so early?

The internal score had dropped 10% below its starting level before the behavioral midpoint in 137 cases. This early drop came between steps 16 and 128 for every task, while the tasks improved at very different times. Without the early MLP columns it came later in 96 cases. Scaling each column to unit length also changed the result. By step 512, the number of cases with a 10% drop fell from 140 to 52. The early drop follows the early MLPs, which all tasks share.

### 7. Do the checkpoints matter?

Here we do not interpolate. For the middle of the two changes, the internal score was in an earlier checkpoint interval in 131 cases. Behavior came first in two. In seven, both middles fell between the same two checkpoints, and six of those were Induction between steps 512 and 1,000. The start and the end also give 131 cases.

### Closing

Before reading an internal change as the sign of one task, check whether other tasks show the same change at the same time. Here the early change is shared, and the tasks differ in the parts they select later.

## Questions you may get

**How does this differ from the submitted paper?**

The submission used 25 shared checkpoints. It compared the first entry of the internal score into the lowest tenth of its range with the behavioral midpoint, and found an internal lead in 131 of 140 cases. With nine more checkpoints between steps 1,000 and 9,000, that same comparison gives 113 of 140, mostly because Induction reaches both events between the same two checkpoints. It compares the end of one change with the middle of the other. The poster and the final version of the paper compare matching points instead. The cross-task interventions and the checks of the early drop are exploratory follow-ups.

**Why the exact bottom and the exact top?**

They are the simplest end points, and they need no extra threshold. An extreme can be a single noisy observation, so we also tried the first entry into the last tenth of the range. That gives 132 leads in place of 131. We changed the definition after seeing the results and then repeated every intervention with the new selections.

**When does Induction reach its bottom?**

At step 1,000 in 27 of 29 cases. Its score passes the midpoint in the interval that ends there in 26 cases, so the internal score is lowest while the behavioral score is still rising. In the other two cases, both at 160M, the internal score is lowest at the final checkpoint.

**Where are the other training runs?**

Panels 3, 6 and 7 use the original 140 trajectories. Panels 4 and 5 compare all five tasks within 24 runs. We later recovered missing observations and remeasured Docstring on two runs. One archived trajectory, 410M seed 8, had a model label inconsistent with its directory. We replaced that entire curve in the additional analysis. The 410M seed 9 checkpoint at step 40,000 has no weights. Removing it for every run gives 33 common checkpoints across all 30 runs. On these 150 trajectories the internal score led at the start in 146 of 150 cases, at the middle in 146 of 150 and at the end in 141 of 150.

**How close together do the five tasks start?**

In one run the five internal scores start to fall close together. The latest start comes a median 2.6 times as many steps into training as the earliest. For the five behavioral scores this factor is 42. The internal scores lie closer together in all 24 complete runs. At the middle of the fall they do so in 22 runs, and at the end the difference is no longer clear.

**How do you get a range for the swaps?**

Five tasks allow 44 assignments in which every task receives a different task’s curve. We tried each one within each complete run. Summing the smallest counts across runs and the largest counts gives the range. At the middle both sums give 118. If we pair a score with each other task’s curve in turn, the internal score leads in 458 of 480 comparisons at the start, 472 of 480 at the middle and 459 of 480 at the end.

**What does green mean on the three model diagrams?**

We checked each task separately to see which MLPs its selections at the bottom contained in at least half of the complete runs at that model size. Green indicates that all five tasks met this threshold. The first one, two and six MLPs qualify at 70M, 160M and 410M. The tasks need not select an MLP in exactly the same runs.

**How did you pick parts and measure their effects?**

We used the checkpoint with the lowest internal score and the checkpoint nearest to the middle of its fall. We ranked columns by the Euclidean norm of their effects over 100 prompts and took the top 2.5%, rounded down. That gives one part at 70M, three at 160M and ten at 410M. At the bottom, 451 of the 490 entries across 120 sets were whole MLPs and 39 were heads. Halfway down, all 490 were MLPs. One whole MLP is larger than one head.

Each ordered comparison tests one task’s own set and another task’s set on the same target prompts. We subtract the intervened score from the clean score and divide by the absolute clean score. A value above one is possible because scores can cross zero. Small denominators make means sensitive to extreme values.

**How do I read the table in panel 5?**

Both columns use the final checkpoint, step 143,000. The first row counts the ordered pairs of tasks with different sets that were both selected before the final checkpoint, 232 of 480 at the bottom and 156 of 480 halfway down. Positive numbers mean that the task’s own selection caused a larger relative drop. For the unique parts we left the common components active. The last two rows split the pairs by whether one of the two tasks is Induction. The counts in parentheses are ordered pairs.

**How certain are these gaps?**

We resampled whole runs within model size 10,000 times. At the bottom the gap of +0.12 has a 95% interval from +0.04 to +0.19. For pairs with Induction the interval is +0.16 to +0.32, and for the other pairs −0.08 to +0.08. Halfway down the gap is −0.01, with an interval from −0.06 to +0.05. The split by task was defined after seeing the results.

**Why does Induction stand out?**

All 112 pairs with Induction have an attention head among the parts that differ. Induction reaches its bottom at step 1,000, when heads have started to matter, and most other selections are made before step 512. In 98 of the 112 pairs only Induction’s selection adds a head, and it was made later. Task, type of part and time of selection therefore go together, and we cannot fully separate them. In the 34 pairs without Induction that contain a head, the gap is −0.01 with a wide interval.

**Does it hold at both larger sizes?**

For pairs with Induction the gap is +0.30 at 160M, with an interval from +0.21 to +0.39, and +0.17 at 410M, with an interval from +0.01 to +0.31. At 70M only one part is selected, and all tasks pick the same MLP.

**What changed on new prompts?**

We repeated the interventions on SVA, Induction, IOI and Docstring with 100 new prompts per task. None of them appeared in the selection batch. Factual had only 16 eligible facts and all appeared at selection, so we restricted both sides to four tasks. The gap for pairs with Induction was +0.21, with an interval from +0.12 to +0.30. For the other pairs it was +0.02, from −0.10 to +0.15.

**What happens with all 30 runs?**

On the common grid of 33 checkpoints the gap for pairs with Induction was +0.23, with an interval from +0.14 to +0.32. For the other pairs it was +0.00, from −0.07 to +0.05.

**Did the choice of the bottom matter for the parts?**

We first selected parts at the first entry into the lowest tenth of the range. That rule gives +0.14 over 224 pairs. The two rules pick different sets for 26 of the 120 targets.

**What if you match heads and MLPs?**

If both sets must contain the same number of heads and MLPs in each third of the layers, 40 pairs from eight runs remain at the bottom, and none of them involves Induction. Their gap is +0.04, and its interval includes zero. This agrees with the other pairs without Induction and does not test the pairs with it.

**What if we use random alternatives instead of the other task’s actual selection?**

We kept the shared parts fixed and drew alternatives of the same type and depth third outside both selected sets. A task’s unique parts lowered its score more than these alternatives, by +0.23 on the original prompts. On new prompts for four tasks the difference was +0.15. This measures selection against a random baseline. Panel 5 compares two actual task selections.

**How does the selection at initialization compare?**

The same rule at step zero already picks 385 of the 490 parts selected at the bottom. Replacing the set from step zero lowers the final score as much as replacing the set from the bottom. A large effect can therefore reflect the scale of a part from the start.

**How is the early drop defined?**

Starting at the fifth checkpoint, we look for the first internal score at least 10% below the mean of its first three observations. We chose the drop on the original 70M trajectories. The 10% and 15% settings tied on both the count of drops in the target window and median lead time. The grid listed 10% first. We kept it for 160M and 410M. Unlike the start of the fall in panel 3, this rule uses only observations up to that step.

**What happens without early MLPs?**

We omitted the MLP columns from the first third of the layers and recomputed effective rank. The early drop came later in 96 cases. In two it had not come by step 512, the end of this check. The other 42 were unchanged. As a control, we omitted one head in each of those same layers. Across repeated draws, every head in those layers was omitted once. Weighting each trajectory equally, the early drop was unchanged in the equivalent of 137.42 of 140 cases and earlier in 2.58. This check changes the columns used to calculate rank. Panel 5 intervenes directly on the model.

**When does the shared internal structure form?**

The largest pattern in the effect table sits on the early MLPs from the start. Its share of the table grows from 45% at initialization to 73% at step 64, and it reaches 71% to 73% at all three model sizes. Over the first steps the internal score mirrors this share, with a median correlation of −0.97 within a trajectory. The early drop comes while this pattern grows, for every task alike.

**Are the early MLPs finished by then?**

They are not. We measured this in all 30 runs at the 34 checkpoints. At step 128 the weights of the early MLPs have covered 0.1% of the way from their initial to their final values. When we copy the early MLPs of step 128 into the final model, the model keeps none of its task scores in the median run. Factual is the exception, where 7 of 30 runs keep at least half. For the 129 cases in which the final model solves a task, we looked for the first step from which the early MLPs of every later checkpoint keep at least half of the score. That step is 20,000 or later in 104 cases. What the model has learned by step 128 is how frequent the tokens are. Its loss without any context is lowest at step 128 or 256 in 28 of 30 runs, and it rises afterward as the model starts to use context.

**What does the early drop mark?**

It marks a phase that all five tasks share and that comes first. The internal score had dropped 10% between steps 16 and 128 for every task. In 22 of the 24 complete runs it had done so for all five tasks before the first task reached its midpoint. Apart from three early IOI cases, no score reached its midpoint before step 700. We did not intervene on training, so we cannot say whether the later gains need this early phase.

**When do attention heads enter the selections?**

They enter at about the same steps for every task. We applied the selection rule at each of the 20 checkpoints through step 9,000. In the 160M and 410M models no selection contained a head through step 128. A head entered in 85 of 92 trajectories, and in 76 of them it first did so between steps 512 and 2,000. For Induction these are the steps at which its score jumps. Its first head came at step 512 or 1,000 in 18 of 19 trajectories. For the other tasks heads often came around the same steps although their scores rose later. In 50 of the 85 trajectories the score had covered less than a tenth of its rise when the first head entered.

After these steps the tasks select different parts. In the 160M runs the overlap between two tasks’ selections fell from 0.84 at step 512 to 0.31 at step 2,000. The entry of heads is a second change that the tasks share in time, but the heads that enter differ between tasks. Of the 107 heads selected at step 2,000 in the two larger models, 83 belonged to one task of their run. The next answer tests whether these parts matter to the score later.

**Does a task depend more on its own parts when all tasks select at the same step?**

It does for selections made from step 1,000 on, and not before. We let all five tasks of a run select at the same checkpoint, for each of the 34 checkpoints, and replaced the parts unique to each selection in the final model. For selections made through step 512 the gap was −0.04 [−0.10, +0.02]. For selections made from step 1,000 on it was +0.44 [+0.38, +0.52]. It was +0.54 [+0.45, +0.66] for pairs with Induction and +0.38 [+0.28, +0.50] for the other pairs, and +0.41 [+0.36, +0.45] on new prompts. It grows with the selection step, from +0.14 at step 1,000 to +0.65 at the final checkpoint. So the advantage in panel 5 is not limited to Induction. By target it was largest for Induction and SVA and smallest for Docstring, and every target's interval lay above zero. Induction is the task whose bottom comes late enough for its selection to differ.

**Exactly which parts matter?**

Early in training it is the first MLPs, on every task. From step 1,000 on the tasks also select attention heads, and these lie in different layers. In the ten 160M runs, 87% of Induction’s selected heads were in layers 4 and 5 of 12, 84% of SVA’s in layers 11 and 12, and most of IOI’s in layers 7 to 10. Factual selected almost no heads. Every task kept selecting the first MLP. We have not tested what these heads compute.

**Why does the internal score rise again?**

After step 512 the effects spread from a few early MLPs to more parts, among them the heads, so fewer parts dominate. The early MLPs held 80% of the squared effect sizes at step 512 and 54% at step 2,000. On four of the five tasks nearly all of the behavioral rise comes after the bottom of the internal score.

**Why do the scores fall again after their highest values?**

We followed every trajectory from its highest score to the end of training. The fall is largest in the smallest model, a median 72% of the rise at 70M against 13% at 410M, and only Factual mostly keeps rising. The head with the largest effect at the highest score loses effect in 101 of 119 trajectories, but it still supports the score at the end in 113. What differs between sizes is the rest of the model. Without that head the model scores lower at the end in 28 of 38 trajectories at 70M and in 20 of 40 at 410M, so the larger model more often makes up for the head.

**Which internal score changes most when a task improves?**

We looked at the checkpoint interval in which each score crosses its midpoint. In the 24 complete runs the task’s own internal score fell by 22% of its range in that interval, while the internal scores of the other four tasks in the same run rose by 9%. The own score fell in 105 of 120 cases. The fall was largest for Induction, 61% against a rise of 25%. It stayed when we scaled every column to unit length. With that scaling it also stayed for Factual, disappeared for IOI and Docstring and reversed for SVA. A change that comes with the score is expected, because the effect table is built from the task’s own score. We found no change of a task’s own that comes before its score and stays after the scaling.

**How is effective rank calculated?**

Divide the singular values of the effect table by their sum. The effective rank is the exponential of the entropy of those proportions. It measures how broadly the effects are distributed across patterns.

**Why does scaling matter?**

Multiplying the whole matrix by a common factor leaves effective rank unchanged. Dividing each nonzero column by its own Euclidean norm changes how strongly each part contributes. At step 64 the median share of the leading right singular vector’s squared weight on early MLPs was 93.1% before scaling and 9.5% afterward. Their share was already 93.1% at initialization. Unit scaling can amplify weak columns. Limiting this amplification by using the median positive norm as a minimum divisor gave 65 early drops by step 512.

We have the tables of all 34 checkpoints for all 140 trajectories. The internal score led at the start, middle and end in 136, 136 and 131 cases before scaling and in 133, 122 and 101 after unit scaling. The start of the fall changes little, and the end depends on the scale of the columns.

**Is the early drop a change in size or in pattern?**

It is mostly a change in size. We kept the direction of every column as it was at initialization and let only the column sizes change. The internal score then still fell by a median 18.7% at step 64, against 26.5% in the data, and it dropped 10% by step 512 in all 140 trajectories. When we kept the sizes and let only the directions change, it fell by 6.0% and dropped 10% in 88. A few early MLP columns grow. Their share of the squared column sizes rises from 65% at initialization to 78% at step 64.

**Do the internal curves depend on the prompts?**

We repeated the 34 measurements for all five tasks on one released Pythia run per size. With two other prompt batches, the median correlations with the original curves were 0.987 and 0.984. The internal score led in 13 to 15 of the 15 cases at every point on every batch.

**Did you check another model family?**

We did. The final paper covers Pythia only. In five Stanford CRFM GPT-2 Small runs the internal score led at the start in 25 of 25 cases, and the same holds for the middle and the end. Every internal score reached its bottom by step 400, and no behavioral midpoint came before step 573. The gap between own and other parts did not appear there. Only three runs had different selections at the bottom, and their mean gap was +0.00.

We later measured the same five runs at 140 public checkpoints. The lead still held in all 25 cases. The finer grid showed no earlier change that the 34 checkpoints had hidden.

**Does the lead appear in every training run?**

It does not. We trained three 70M models on WikiText-103 for 2,048 steps. The internal score led at the start in 5 of 15 cases, at the middle in 9 of 15 and at the end in 10 of 15. The scores rose little in these short runs, and all tasks selected the same parts.
