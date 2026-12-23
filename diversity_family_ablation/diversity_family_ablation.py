# -*- coding: utf-8 -*-
"""The indicator-family ablation of Fig. 5(b) and Table S2, with each family as Section III-B
defines it.

Notebook cell 116 builds its "drop_diversity_block" by removing the indicators whose names start
with "diversity" or "mean_pairwise_dist". Section III-B defines the diversity family differently:
the twelve indicators whose names start with "diversity" or "div_" (the mean distance to the
centroid, its ratio to the initial value, and the rate and shape of its decay); the mean pairwise
distance belongs to the exploration family. Both sets hold twelve indicators, so the counts agree,
but four members differ. The paper reports the family as defined: 0.780 without it, against 0.782
for the notebook's block. This script computes both, with the same model and the same
leave-one-problem-out folds as the notebook.

    python diversity_family_ablation.py --data <the notebook's results folder>

--data must hold labels.csv and partA_features.parquet, which the notebook writes.
"""
import os, sys, io, argparse, contextlib, collections

# framework_core.py (verbatim notebook cells) lives in the sibling cec2017_validation folder.
_CORE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cec2017_validation"))
sys.path.insert(0, _CORE)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

with contextlib.redirect_stdout(io.StringIO()):     # the notebook cells print set-up notes
    import framework_core as fc

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--data", required=True, help="the notebook's results folder")
a = ap.parse_args()

F = pd.read_parquet(os.path.join(a.data, "partA_features.parquet"))
L = pd.read_csv(os.path.join(a.data, "labels.csv"))
data = L.merge(F, on="run_id", how="left")
FCOLS = [c for c in F.columns if c != "run_id"]
assert len(FCOLS) == 58 and len(data) == 499 and data[FCOLS].notna().any(axis=1).all()
y, groups = data.label.values, data.problem.values
cv = GroupKFold(n_splits=len(np.unique(groups)))     # leave-one-problem-out, ten folds


def family(c):
    """Notebook cell 86's feature_family, the families of Section III-B and Fig. 5(a)."""
    if c.startswith(("stagnation", "max_stagnation")):
        return "stagnation"
    if c.startswith(("diversity", "div_")):
        return "diversity"
    if c.startswith(("improved", "improve", "rel_improvement")):
        return "exploitation (improvement)"
    if c.startswith(("coverage", "dispersion", "mean_pairwise", "dist_to_elite", "redundancy")):
        return "exploration (spread)"
    return "convergence (fitness)"


def auroc(cols):
    p = cross_val_predict(fc.make_calibrated(), data[cols].values, y, cv=cv, groups=groups,
                          method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


print("families:", dict(collections.Counter(family(c) for c in FCOLS)))
SETS = [
    ("Full set", FCOLS),
    ("Without exploration (family)", [c for c in FCOLS if family(c) != "exploration (spread)"]),
    ("Without diversity (family, as reported)", [c for c in FCOLS if family(c) != "diversity"]),
    ("Without stagnation (family)", [c for c in FCOLS if family(c) != "stagnation"]),
    ("Notebook cell 116: without diversity* and mean_pairwise_dist*",
     [c for c in FCOLS if not c.startswith(("diversity", "mean_pairwise_dist"))]),
    ("Diversity, pairwise distance, coverage (cell 116 diversity_only)",
     [c for c in FCOLS if c.startswith(("diversity", "mean_pairwise_dist", "coverage"))]),
]
full = None
for name, cols in SETS:
    v = auroc(cols)
    full = v if full is None else full
    print(f"{name:66s} {len(cols):2d} indicators  AUROC {v:.4f}  change {v - full:+.4f}")
