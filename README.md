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
| Diagnosis, external CEC2017 suite | AUROC **0.794** |
| Intervention vs budget-matched baseline (29 problems) | **−0.0146**, better on 25 of 29, *p* = 0.000003 |
| Learned timing vs random timing (29 problems) | **−0.0050**, better on 16 of 29, *p* = 0.2383 |
| Learned vs random timing, count and strengths exactly matched | **−0.0008**, smallest adjusted permutation *p* = 0.8086 |
| Learned controller vs fixed stagnation rule | indistinguishable (+0.0008, adjusted *p* = 0.9487) |

Negative values favour the intervention; the outcome measure is normalized gap,
which is lower-is-better.

## Design

**Part A — benchmark suite, optimum known.** Ten continuous minimisation problems
at 10 and 30 dimensions, every optimum displaced from the origin so that an
optimizer drawn to the centre of the domain is not flattered. Four unmodified
optimizers (GA, PSO, DE, GWO), population 40, 200 iterations, twelve seeds —
960 baseline runs, of which 499 are labelled. Validation is leave-one-problem-out.

Rosenbrock produced no poor outcome under any optimizer or seed, so discrimination
is undefined there and it is excluded from every per-problem analysis. Intervention
arms therefore run on **nine** problems: 9 × 4 × 12 = **432 paired runs per arm**.

**Part B — feature selection, no optimum known.** CICIDS2017, 51 features, 28,000
search rows and 12,000 test rows. 640 baseline runs, 384 labelled. Validation is
leave-one-algorithm-out.

**Replication.** Twenty further problems, never seen during development, scored by
the frozen model: 20 × 4 × 12 = 960 paired runs per arm.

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

The notebook executes both parts of the study end to end. Run the cells in order
from the top: the first cell sets the results directory and the run configuration,
and every later cell depends on it.

Outputs are cached to disk and keyed by a fingerprint of the code that produced
them, so re-running a cell whose inputs have not changed reloads the cached result
instead of recomputing it. Changing a benchmark function, a mechanism or a gate
constant changes the fingerprint and invalidates the affected caches automatically.

A full run from empty caches is long — the study is roughly 100 GPU-free CPU hours
in total. The notebook ships with its outputs intact so the results can be read
without re-running anything.

## Contents

```
full_framework.ipynb   the complete study, both parts, with outputs
requirements.txt       pinned versions the committed results were produced under
figures/               the seven figures as they appear in the paper
```

## Data

CICIDS2017 is publicly available from its original distributors and is not
redistributed here. The benchmark functions are standard. The CEC2017 suite is used
through `opfunu` 1.0.1. Before use, all twenty-nine functions (F1 to F29) were checked
at thirty dimensions at the stated optimum and at 226 further points each, 6,583
evaluations in all, with no discrepancies.

## Results data

The run-level results are archived separately (see the Data Availability statement
in the paper) as Parquet files, one per arm, keyed by problem, dimension,
optimizer and seed. With them the statistics in the paper can be recomputed in
minutes; without them the notebook regenerates everything from scratch, which takes
on the order of 100 CPU hours.

Three files carry the twenty-problem replication: `run_rep_baseline.parquet`,
`run_rep_elite_shell.parquet` and `run_rep_random_ctrl.parquet`.

There is deliberately **no stored file for the budget-matched arm**. It is
reconstructed from the baseline runs at the matched evaluation budget whenever it
is needed, and because every run is explicitly seeded it reproduces exactly. The
same applies to the matched arms of the main study. Nothing is missing.

## Citation

To be completed on acceptance.
