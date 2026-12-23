# -*- coding: utf-8 -*-
"""The 29-problem timing test of Section IV-D: learned timing against random timing of the
same mechanism, pooled over the nine original problems and the twenty replication problems.

The paper reports a pooled timing contrast of -0.0002, favoring the learned arm on 12 of 29
problems, Wilcoxon p = 0.5362. Notebook cell 507 prints a different figure for this test,
-0.0050 on 16 of 29 at p = 0.2383, because for the nine original problems it pools the random
trigger that fires four mechanisms in rotation (run_random_ctrl), while for the twenty
replication problems the random control fires the elite shell alone. Only the second
pairing holds the mechanism fixed on both sides, so it is the one the paper reports.

The same-mechanism random arm on the nine original problems is the one notebook cell 296
runs ("random_elite_design"): the elite shell alone, at random moments, at the firing rate
calibrated in cell 164 (printed there as 0.4238, the value an eight-step bisection settles on,
217/512), with the same per-seed generator as every other Part A arm. Cell 296 does not save
it, so this script runs it again (432 runs, about 5 minutes on two cores) and reads every
other arm from the notebook's own run files.

    python pooled_timing_29.py --data <the notebook's results folder on Drive> --out outputs

--data must hold run_elite_shell.parquet, run_rep_elite_shell.parquet and
run_rep_random_ctrl.parquet; if run_random_ctrl.parquet is there too, the script also prints
the cell-507 pairing for comparison. Negative values favor the learned arm.
"""
import os, sys, io, argparse, contextlib

# framework_core.py (verbatim notebook cells) lives in the sibling cec2017_validation folder.
_CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cec2017_validation")
_CORE = os.path.abspath(_CORE)
sys.path.insert(0, _CORE)
os.environ["PYTHONPATH"] = _CORE + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from scipy.stats import wilcoxon

with contextlib.redirect_stdout(io.StringIO()):     # the notebook cells print set-up notes
    import framework_core as fc

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--data", required=True, help="the notebook's results folder")
ap.add_argument("--out", default="outputs", help="where to write the re-run arm and the table")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

NINE = ["ackley", "griewank", "happycat", "rastrigin", "salomon",
        "schaffer", "schwefel", "sphere", "weierstrass"]   # Rosenbrock has no poor outcomes
RATE = 217 / 512                                          # cell 164: "random rate ... 0.4238"
K = ["problem", "dim", "optimizer", "seed"]


def gaps(traj, f_ref):
    """Normalized gap per run, computed as the notebook's score() does: the run's own first and
    last best fitness against the problem's known optimum value."""
    t = traj.sort_values(["run_id", "iteration"])
    g = t.groupby("run_id").agg(problem=("problem", "first"), dim=("dim", "first"),
                                optimizer=("optimizer", "first"), seed=("seed", "first"),
                                fi=("best_fitness", "first"), ff=("best_fitness", "last"),
                                n=("n_interventions", "first"))
    fr = g.problem.map(f_ref).astype(float)
    g["gap"] = (g.ff - fr) / np.maximum(g.fi - fr, 1e-12)
    return g.set_index(K).sort_index()


def load(name):
    p = os.path.join(a.data, f"{name}.parquet")
    cols = ["run_id", "iteration", "best_fitness", "n_interventions"] + K
    return pd.read_parquet(p, columns=cols)


# ---- 1. the nine original problems: learned arm from the notebook, random arm re-run --------
def factory(p, d, o, s):
    # cell 164's make_factory with mode="random": the model is never consulted in this mode
    return fc.Controller(None, None, fc.BENCHMARKS[p]["bounds"], threshold=0.229,
                         mechanisms=("elite_shell",), mode="random", fire_rate=RATE,
                         rng=np.random.default_rng(10_000 + s))

rerun_p = os.path.join(a.out, "random_elite_design.parquet")
if os.path.exists(rerun_p):
    rnd = pd.read_parquet(rerun_p)
    print("random elite-shell arm loaded from", rerun_p)
else:
    rnd = fc.run_batch(NINE, [30], fc.OPTIMIZERS, fc.SEEDS, fc.ITERS,
                       factory=factory, tag="random_elite_design", n_jobs=2)
    rnd[["run_id", "iteration", "best_fitness", "n_interventions"] + K].to_parquet(rerun_p, index=False)

REF9 = {p: float(fc.BENCHMARKS[p]["fopt"]) for p in NINE}
L9 = gaps(load("run_elite_shell"), REF9)
R9 = gaps(rnd, REF9)
assert L9.index.equals(R9.index) and len(L9) == 432, "the nine-problem arms do not pair"
assert np.allclose(L9.fi, R9.fi), "first best fitness differs: not the same initial populations"
print(f"nine problems: learned {L9.n.mean():.2f} firings per run, random {R9.n.mean():.2f} "
      "(cell 296 prints 5.30 and 5.42)")
d9 = (L9.gap - R9.gap).groupby(level="problem").mean()

# ---- 2. the twenty replication problems, both arms from the notebook ------------------------
Lr = load("run_rep_elite_shell"); Rr = load("run_rep_random_ctrl")
REF20 = {p: 0.0 for p in Lr.problem.unique()}   # cell 507: every new benchmark's optimum is 0
L20 = gaps(Lr, REF20); R20 = gaps(Rr, REF20)
assert L20.index.equals(R20.index) and len(L20) == 960, "the replication arms do not pair"
d20 = (L20.gap - R20.gap).groupby(level="problem").mean()
print(f"twenty problems: learned minus random {d20.mean():+.4f}, learned better on "
      f"{int((d20 < 0).sum())} of 20, Wilcoxon p = {wilcoxon(d20).pvalue:.4f} "
      "(cell 507 prints -0.0011, 9/20, 0.7841)")

# ---- 3. pooled over 29 problems ---------------------------------------------------------------
def pooled(nine, label):
    v = pd.concat([nine, d20])
    assert len(v) == 29
    print(f"\n29 problems, {label}\n   mean {v.mean():+.4f}, learned better on "
          f"{int((v < 0).sum())} of 29, Wilcoxon p = {wilcoxon(v).pvalue:.4f}")
    return v

v = pooled(d9, "random control fires the elite shell on all 29 (reported in the paper)")
print(f"   nine original problems alone: {d9.mean():+.4f}, learned better on "
      f"{int((d9 < 0).sum())} of 9")
pd.DataFrame({"learned_minus_random": v,
              "suite": ["original"] * 9 + ["replication"] * 20}
             ).rename_axis("problem").to_csv(os.path.join(a.out, "pooled_timing_29_problems.csv"))

if os.path.exists(os.path.join(a.data, "run_random_ctrl.parquet")):
    A9 = gaps(load("run_random_ctrl"), REF9)
    pooled((L9.gap - A9.gap).groupby(level="problem").mean(),
           "four-mechanism random trigger on the nine (the pairing notebook cell 507 prints)")

print("\nwritten:", os.path.join(a.out, "pooled_timing_29_problems.csv"))
