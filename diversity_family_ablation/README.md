# Indicator-family ablation (Fig. 5(b), Table S2)

Script behind the indicator-family ablation in Fig. 5(b) and Table S2 of *Trajectory-Based
Prediction of Poor Outcomes in Population Metaheuristics: Evaluating Learned Triggers Against
Progressively Matched Controls*.

## Why this script exists

Section III-B of the paper defines the diversity family as the twelve indicators whose names start
with `diversity` or `div_`: the mean distance to the population centroid, its ratio to the initial
value, and the rate and shape of its decay. Notebook cell 116 builds its "without diversity" set
differently. It removes the indicators that start with `diversity` or `mean_pairwise_dist`, so it
takes out the four mean-pairwise-distance indicators, which belong to the exploration family, and
keeps the four `div_` decay indicators. Both sets hold twelve indicators, but four members differ.

The paper reports the family as defined:

| Set removed | Indicators left | AUROC | Change |
|---|---|---|---|
| Diversity family, as in the paper | 46 | 0.780 | −0.002 |
| Notebook cell 116's block | 46 | 0.782 | 0.000 |

The conclusion is the same either way: removing the exploration, diversity or stagnation family
costs at most 0.008. The 16-indicator subset in Fig. 5(b) is cell 116's `diversity_only` set
(diversity level, mean pairwise distance and coverage), labeled in the figure by what it holds.

## Running

```bash
pip install -r ../cec2017_validation/requirements.txt
python diversity_family_ablation.py --data <the notebook's results folder>   # about 2 min
```

`--data` must hold `labels.csv` and `partA_features.parquet`, both written by the notebook. The model
code is `framework_core.py` in the sibling `cec2017_validation` folder, so keep the two folders side
by side. Use the library versions in that `requirements.txt`: gradient boosting can give slightly
different scores under other versions.

## Expected output

| Set | Indicators | AUROC |
|---|---|---|
| Full set | 58 | 0.782 |
| Without exploration | 38 | 0.785 |
| Without diversity (family, as reported) | 46 | 0.780 |
| Without stagnation | 53 | 0.774 |
| Notebook cell 116's diversity block | 46 | 0.782 |
| Diversity, pairwise distance, coverage | 16 | 0.675 |
