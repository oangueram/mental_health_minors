# Results

- Minors analysed (ages 4-14, complete SDQ): **2731**
- At-risk prevalence (SDQ TDS >= 14): 11.97% unweighted, 11.92% weighted with `FACTORMENOR`
- Train / test: 2184 / 547 (65 positive cases in test)
- Predictors after train-only missingness filter: 143
- Hyperparameters: library-style defaults (run `python tune.py` to tune)

## 5-fold cross-validation (train only)

| Model | CV ROC-AUC | CV PR-AUC | Threshold best F1 (OOF) | Threshold recall >= 75% (OOF) |
|---|---|---|---|---|
| Baseline: LogReg (age, sex, region) | 0.620 ± 0.051 | 0.182 ± 0.038 | 0.55 | 0.42 |
| Logistic Regression (L2) | 0.701 ± 0.019 | 0.309 ± 0.029 | 0.70 | 0.24 |
| Random Forest (default params) | 0.771 ± 0.024 | 0.435 ± 0.044 | 0.47 | 0.35 |
| HistGradientBoosting (default params) | 0.746 ± 0.043 | 0.385 ± 0.060 | 0.46 | 0.17 |

## Held-out test set (evaluated once, thresholds fixed beforehand on OOF predictions)

Random-classifier PR-AUC = prevalence in test = 0.119. Intervals are 95% stratified bootstrap CIs (2,000 resamples).

| Model | ROC-AUC [95% CI] | PR-AUC [95% CI] | Best-F1 thr.: P / R / F1 | Screening thr.: Recall / Precision / % flagged |
|---|---|---|---|---|
| Baseline: LogReg (age, sex, region) | 0.653 [0.581, 0.719] | 0.203 [0.155, 0.282] | 0.19 / 0.52 / 0.28 | 0.75 / 0.15 / 59% |
| Logistic Regression (L2) | 0.722 [0.648, 0.787] | 0.310 [0.230, 0.435] | 0.34 / 0.38 / 0.36 | 0.77 / 0.18 / 51% |
| Random Forest (default params) | 0.765 [0.695, 0.825] | 0.357 [0.266, 0.485] | 0.34 / 0.49 / 0.41 | 0.78 / 0.20 / 46% |
| HistGradientBoosting (default params) | 0.771 [0.698, 0.834] | 0.411 [0.310, 0.528] | 0.40 / 0.49 / 0.44 | 0.80 / 0.21 / 45% |
