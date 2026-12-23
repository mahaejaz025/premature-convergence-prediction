# Trajectory-Based Prediction of Poor Outcomes in Population Metaheuristics

Code and figures for the paper *Trajectory-Based Prediction of Poor Outcomes in
Population Metaheuristics: Evaluating Learned Triggers Against Progressively Matched
Controls*.

## What this study does

A calibrated classifier reads a running optimizer's own trajectory and estimates
the risk that the run will end in a poor solution. When the estimated risk crosses
a committed threshold of **0.229**, a corrective mechanism fires. The question the
paper asks is not whether that pipeline works, but whether the **learned trigger**
is what makes it work.

It is not. Once controls are matched on the mechanism, on the strength of the
intervention and on how often it fires, the apparent benefit of learned timing
disappears. A two-line stagnation counter performs indistinguishably.

## Headline results

| Claim | Result |
|---|---|
| Diagnosis, leave-one-problem-out | AUROC **0.782** |
| Diagnosis, external CEC2017 suite (25 functions), controller's running-window model | AUROC **0.790** |
| Intervention vs budget-matched baseline (29 problems) | **−0.0146**, better on 25 of 29, *p* = 0.000003 |
| Learned vs random timing of the same mechanism (29 problems) | **−0.0002**, better on 12 of 29, *p* = 0.5362 |
| Learned vs random timing, count and strengths exactly matched | **−0.0008**, smallest adjusted permutation *p* = 0.8086 |
| Learned controller vs fixed stagnation rule | indistinguishable (+0.0008, adjusted *p* = 0.9487) |
| CEC2017: intervention vs budget-matched baseline | **−0.0045** [−0.0074, −0.0019], better on 17 of 25 functions |
| CEC2017: learned vs count-matched random timing | **+0.0019** [+0.0008, +0.0032], learned better on 3 of 25 functions |

Negative values favor the intervention; the outcome measure is normalized gap,
which is lower-is-better.

## Design

**Part A — benchmark suite, optimum known.** Ten continuous minimization problems
at 10 and 30 dimensions, every optimum displaced from the origin so that an
optimizer drawn to the center of the domain is not flattered. Four unmodified
optimizers (GA, PSO, DE, GWO), population 40, 200 iterations, twelve seeds:
960 baseline runs, of which 499 are labeled. Validation is leave-one-problem-out.

Rosenbrock produced no poor outcome under any optimizer or seed, so discrimination
is undefined there and it is excluded from every per-problem analysis. Intervention
arms therefore run on **nine** problems: 9 × 4 × 12 = **432 paired runs per arm**.

**Part B — feature selection, no optimum known.** CICIDS2017, 51 features, 28,000
search rows and 12,000 test rows. 640 baseline runs, 384 labeled. Validation is
leave-one-algorithm-out.

**Replication.** Twenty further problems, never seen during development, scored by
the frozen model: 20 × 4 × 12 = 960 paired runs per arm.

**External validation (CEC2017).** The frozen model and controller applied to the
CEC2017 suite at 30 dimensions. Four functions (F9, F15, F19, F21) are excluded
because the `opfunu` 1.0.1 implementation reaches values below their published
optimum, so every reported figure uses the other 25 functions: 25 × 4 × 12 =
**1,200 runs per arm**. The timing control fires exactly as many times as each
learned run. The scripts are in [`cec2017_validation/`](cec2017_validation/).

## Reproducibility

Every run is keyed by problem, dimension, optimizer and seed, and every stochastic
component draws from an explicitly seeded generator, so a named run reproduces
exactly.

Confirmation seeds were held out and the decision rule was fixed in writing before
they were generated. Part A confirms on seeds **100–111**, Part B on **200–223**.
The configuration that produced the confirmation results is recorded with a
fingerprint over every constant that can change a trajectory.

Reproducibility is bounded by the software environment as well as by the seeds:
both model families are library estimators whose internals a seed does not fix.
Use the pinned versions in `requirements.txt`.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook full_framework.ipynb
```

The notebook executes Parts A and B of the study end to end. Run the cells in order
from the top: the first cell sets the results directory and the run configuration,
and every later cell depends on it.

Outputs are cached to disk. The development runs, their matched baselines and the
Part B confirmation runs are keyed by a fingerprint of the code that produced them, so
re-running a cell whose inputs have not changed reloads the cached result instead of
recomputing it, and changing a benchmark function, a mechanism or a gate constant
invalidates the affected caches automatically. The Part A confirmation runs (seeds
100–111) are cached by file name alone: delete those files before re-running them
under a changed configuration.

A full run from empty caches is long: the study is roughly 100 CPU hours in total,
with no GPU needed. The notebook ships with its outputs intact so the results can
be read without re-running anything.

The CEC2017 results (Section IV-E of the paper) come from the scripts in
`cec2017_validation/`, which reuse the notebook's code. Its own README gives the
steps, the expected results and the library versions they need.

The pooled 29-problem timing test (*p* = 0.5362 in the results table above) comes from the
script in `pooled_timing_29/`. The notebook's replication cell (`CELL R2`) prints a
different figure for this test, *p* = 0.2383, because for the nine original problems
it pools the random trigger that fires four mechanisms in rotation, while the twenty
new problems use random timing of the elite shell alone. The script pairs the learned
arm with random timing of the same mechanism on all 29 problems, as the paper reports.
Its README explains the difference and gives the expected output.

The indicator-family ablation of Fig. 5(b) comes from the script in
`diversity_family_ablation/`, which removes each family as the paper defines it. The
notebook's ablation cell removes a slightly different set for diversity, which is why
it prints 0.782 where the paper reports 0.780; the folder's README explains the difference.

One check cell near the end of the notebook (`CELL K`) prints "DRIFT" against the
held-out AUROCs of Fig. 3. It scores the uncalibrated model and, for the algorithm
rows, each optimizer's runs under leave-one-problem-out rather than leave-one-algorithm-out,
so it measures something different from the figure. The committed calibrated model
reproduces every value in Fig. 3 exactly.

## Contents

```
full_framework.ipynb   Parts A and B of the study, with outputs
requirements.txt       pinned versions the committed results were produced under
figures/               the seven figures as they appear in the paper
cec2017_validation/    scripts and results for the CEC2017 external validation
pooled_timing_29/      script for the pooled 29-problem timing test
diversity_family_ablation/  script for the indicator-family ablation (Fig. 5)
```

## Data

CICIDS2017 is publicly available from its original distributors and is not
redistributed here. The benchmark functions are standard. The CEC2017 suite is used
through `opfunu` 1.0.1. All twenty-nine functions (F1 to F29) were checked at thirty
dimensions at the stated optimum and at 226 further points each, 6,583 evaluations
in all, with no discrepancies at those points. Four functions (F9, F15, F19, F21)
nonetheless reach values below their stated optimum elsewhere in the search box and
are excluded from the reported results.

## Results data

The run-level results are archived separately as Parquet files, one per arm, keyed
by problem, dimension, optimizer and seed. With them the statistics in the paper
can be recomputed in minutes; without them the notebook regenerates everything from
scratch, which takes on the order of 100 CPU hours.

Three files carry the twenty-problem replication: `run_rep_baseline.parquet`,
`run_rep_elite_shell.parquet` and `run_rep_random_ctrl.parquet`.

There is deliberately **no stored file for the budget-matched arm**. It is
reconstructed from the baseline runs at the matched evaluation budget whenever it
is needed, and because every run is explicitly seeded it reproduces exactly. The
same applies to the matched arms of the main study. Nothing is missing.

## Citation

To be completed on acceptance.
