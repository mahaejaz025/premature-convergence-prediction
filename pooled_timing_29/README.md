# Pooled 29-problem timing test

Script behind the pooled timing result in Section IV-D of *Trajectory-Based Prediction of Poor
Outcomes in Population Metaheuristics: Evaluating Learned Triggers Against Progressively
Matched Controls*: learned timing against random timing of the same mechanism, over the nine
original problems and the twenty replication problems together.

## Why this script exists

The notebook prints a different figure for this test. Notebook cell 507 pools the nine
original problems using the random trigger that fires four mechanisms in rotation, but the
twenty replication problems using a random control that fires the elite shell alone. Only
pairing the learned arm with the elite-shell-only control on all 29 problems holds the
mechanism fixed, so that is the contrast the paper reports.

| Pairing for the nine original problems | Mean | Learned better | Wilcoxon p |
|---|---|---|---|
| Elite shell at random moments (reported in the paper) | −0.0002 | 12 of 29 | 0.5362 |
| Four mechanisms at random moments (notebook cell 507) | −0.0050 | 16 of 29 | 0.2383 |

Negative values favor the learned arm. Each value is a problem mean of the paired difference in
normalized gap, and the test treats the 29 problems as the units.

## What it does

1. Re-runs the elite-shell-only random arm on the nine original problems: notebook cell 296's
   `random_elite_design` arm, at the firing rate calibrated in cell 164 (0.4238), with the same
   per-seed generator as every Part A arm. Cell 296 runs it but does not save it.
2. Reads the learned arm (`run_elite_shell.parquet`) and both replication arms
   (`run_rep_elite_shell.parquet`, `run_rep_random_ctrl.parquet`) from the notebook's own
   results folder.
3. Computes each run's normalized gap as the notebook's `score()` does, takes problem means of
   learned minus random, and pools the 9 + 20 means into one Wilcoxon signed-rank test.

If `run_random_ctrl.parquet` is also in the folder, the script prints the cell-507 pairing as well.

The run code is `framework_core.py` in the sibling `cec2017_validation` folder: notebook cells
copied verbatim. Keep the two folders side by side.

## Running

```bash
pip install -r ../cec2017_validation/requirements.txt
python pooled_timing_29.py --data <the notebook's results folder> --out outputs   # about 5 min
```

The re-run arm is saved as `outputs/random_elite_design.parquet` and reused on later runs. The
29 problem means are saved as `outputs/pooled_timing_29_problems.csv`.

The parallel workers replay the notebook's set-up messages (the shift manifest and a placeholder
threshold of 0.75) while the arm runs. The random arm never consults the model or the
threshold, so these messages can be ignored; the results are printed after them.

## Expected output

| Result | Value |
|---|---|
| Nine problems, firings per run | learned 5.30, random 5.42 (as printed by cell 296) |
| Nine problems, learned minus random | +0.0016, learned better on 3 of 9 |
| Twenty problems, learned minus random | −0.0011, learned better on 9 of 20, p = 0.7841 (as printed by cell 507) |
| All 29 problems | −0.0002, learned better on 12 of 29, p = 0.5362 |
