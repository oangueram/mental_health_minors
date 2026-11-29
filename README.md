# Predicting Child Mental-Health Risk (SDQ) from the Spanish Health Survey 2023

A classification model that estimates the probability that a child aged 4-14 scores in the at-risk range of the **Strengths and Difficulties Questionnaire (SDQ)**, using lifestyle, physical-health, healthcare-use and household variables from the **Spanish Health Survey 2023** (*Encuesta de Salud de España*, ESdE; Ministry of Health and INE).

**Main result:** on the held-out test set, tree-based models reach a ROC-AUC of **0.76-0.78** (95% CIs of roughly [0.70, 0.83]). A baseline that only knows age, sex and region reaches 0.65. The predictive signal is real but moderate. To catch 75-80% of at-risk children, the model has to flag 42-46% of all children, and only about 1 in 5 alerts is a true case. **This is not a clinical tool.** It is an analysis of survey data.

---

## 1. Data

| | |
|---|---|
| Source | [Encuesta de Salud de España 2023](https://www.sanidad.gob.es/estadEstudios/estadisticas/encuestaSaludEspana/home.htm), microdata processed by INE |
| Files | `ESdEmenor_2023.tab` (child questionnaire), `ESdEhogar_2023.tab` (household questionnaire) and the record designs `dr_ESdEmenor_2023.xlsx` and `dr_ESdEhogar_2023.xlsx` |
| Analysed sample | 2,731 children aged 4-14 with a complete SDQ |

The microdata are **not included in this repository**. Download them in CSV/TAB format from the ESdE 2023 page of the Spanish Ministry of Health and place them in `data/`. The ministry has revised the files several times (child BMI on 01/09/2025, household file on 16/10/2025 and 16/04/2026), so a different version may give slightly different figures.

### Target variable

The SDQ is answered by an adult informant, usually a parent. The *Total Difficulties Score* (TDS, 0-40) is the sum of four 0-10 subscales: emotional symptoms (`MSALMENT1`), conduct problems (`MSALMENT2`), hyperactivity/inattention (`MSALMENT3`) and peer problems (`MSALMENT4`).

`y = 1` if TDS ≥ 14, which corresponds to the borderline plus abnormal bands of the parent-report SDQ (Goodman). Prevalence is **11.97%** unweighted and **11.92%** weighted with the survey expansion factor `FACTORMENOR`.

The SDQ is only administered to children aged 4-14. From age 15, respondents answer the adult questionnaire. 189 children aged 4-14 (6.5%) are excluded because their SDQ is incomplete.

---

## 2. Methodology

**Non-response codes.** They are read per variable from the official record designs (`src/codebook.py`): "No sabe" (don't know), "No contesta" (no answer) and "No consta" (not recorded). Scales are also recoded for interpretability: yes/no becomes 1/0, and housing problems go from 0 (none) to 2 (a lot). An earlier version used a heuristic ("a 9 in a variable with 10 or fewer distinct values is missing") that erased real values, such as code 9 = *university degree* in the education variable.

**Removal of target-leaking variables.** The following are excluded:
- the SDQ subscales, prosocial behaviour (`MSALMENT5`) and quality of life (`MCALVIDA`);
- prior diagnoses of conduct/hyperactivity disorder, mental disorder and autism spectrum disorder (`B2_6*`, `B2_7*`, `B2_9*`);
- limitation due to chronic conditions and the type of condition (`B3m`, and `B4m`, which includes the category "Mental");
- tranquillisers and "other medicines" (`H2_7*`, `H2_15*`, where ADHD medication would be recorded);
- psychologist/psychiatrist visits and unmet mental-health care (`F8_2m`, `I4_4m`).

**Engineered features,** computed row by row without imputation:
- weekday and weekend screen hours. `K3bm` and `K4bm` are only recorded when the answer to `K3m`/`K4m` is "one hour or more"; otherwise they are set to 0 or 0.5 h;
- screen-to-sleep ratio;
- sleep deficit relative to the age-specific recommendation;
- minors per adult in the household;
- an unhealthy-diet index, from the weekly frequencies of 4 "healthy" and 4 "unhealthy" food groups.

**Evaluation protocol** (`run_experiments.py`). No decision is made by looking at the test set:
1. Stratified 80/20 split (2,184 / 547 children; 65 positives in test). Each child comes from a different household, so there is no household-level leakage between train and test.
2. Columns with ≤ 50% missing values are kept, computed on the training set only (143 predictors).
3. All imputation and encoding happen inside scikit-learn pipelines (`src/models.py`), so they are fitted on the training data of each fold.
4. Stratified 5-fold cross-validation on the training set. The *out-of-fold* predictions are used to fix two decision thresholds: the one that maximises F1 and a screening threshold (recall ≥ 75%).
5. Each model is refitted on the full training set and evaluated **once** on the test set with those thresholds. Confidence intervals come from a stratified bootstrap (2,000 resamples).

**Hyperparameters.** `tune.py` runs a Bayesian search (Optuna, TPE) that maximises cross-validated PR-AUC **on the training set only** and saves the result to `reports/best_params.json`. Each search starts from the default configuration, so tuning cannot end up worse than the starting point. Without that file, models use default parameters and their names say so.

**Models:**
- baseline (logistic regression with age, sex and region only);
- L2 logistic regression;
- Random Forest;
- HistGradientBoosting;
- LightGBM, with native categorical splits;
- XGBoost;
- a soft-voting ensemble (average of probabilities, equal weights fixed in advance).

Class imbalance is handled with `class_weight="balanced"` or `scale_pos_weight`.

---

## 3. Results

Held-out test set: 547 children, 65 positives. A random classifier has a PR-AUC equal to the prevalence, 0.119. The full table, including cross-validation results, is generated automatically in [`reports/results.md`](reports/results.md).

| Model | ROC-AUC [95% CI] | PR-AUC [95% CI] | Screening: recall / precision / % flagged |
|---|---|---|---|
| Baseline: age, sex, region | 0.653 [0.581, 0.719] | 0.203 [0.155, 0.282] | 0.75 / 0.15 / 59% |
| Logistic regression (L2) | 0.722 [0.648, 0.787] | 0.310 [0.230, 0.435] | 0.77 / 0.18 / 51% |
| Random Forest (Optuna) | 0.761 [0.691, 0.822] | 0.348 [0.259, 0.478] | 0.75 / 0.20 / 44% |
| HistGradientBoosting (defaults) | 0.771 [0.698, 0.834] | 0.411 [0.310, 0.528] | 0.80 / 0.21 / 45% |
| LightGBM (Optuna) | 0.766 [0.696, 0.826] | 0.403 [0.298, 0.521] | 0.71 / 0.20 / 42% |
| XGBoost (Optuna) | 0.777 [0.708, 0.835] | 0.364 [0.273, 0.486] | 0.82 / 0.21 / 46% |
| Ensemble LGBM + XGB + RF | 0.772 [0.702, 0.832] | 0.390 [0.292, 0.522] | 0.74 / 0.20 / 45% |

Hyperparameters were tuned with Optuna (100 trials per model, cross-validated PR-AUC on the training set only). The screening column uses the threshold fixed on out-of-fold predictions to reach recall ≥ 75%; the recall actually obtained on the test set ranges from 0.71 to 0.82.

![ROC and PR curves](reports/model_performance_curves.png)

**Takeaways:**
- The survey variables add information beyond demographics: ROC-AUC rises from 0.65 to 0.77.
- With 65 positives in the test set, the intervals are wide and overlap across all tree-based models. No model can be said to be better than another.
- Optuna tuning does not noticeably improve on default parameters: the untuned HistGradientBoosting performs at the same level. The ceiling is the information in the data, not the model configuration.
- The ensemble has the best cross-validated PR-AUC (0.441), but it does not beat the individual models on the test set.
- At the screening threshold, the models flag 42-46% of all children with a precision of about 20%. As a population-screening tool, that cost is high.

### Features most associated with the prediction

![Feature importance](reports/feature_importance.png)

The most important features are:
- the child's **general health as perceived** by the parent;
- **healthcare use**: time since the last specialist visit and speech-therapist visits;
- **dental hygiene and dental health**;
- **sleep**: hours and deficit relative to age;
- **physical activity** and some dietary habits.

The model to explain is chosen by cross-validated PR-AUC among the individual models. The Random Forest was selected, so the chart shows permutation importance: how much the test-set PR-AUC drops when a feature's values are shuffled. This method does not show the direction of the association. Full details are in `reports/feature_importance.csv`. When the selected model is LightGBM and `shap` is installed, the pipeline uses SHAP values instead and computes the direction as the sign of the Spearman correlation between each feature's value and its SHAP value.

---

## 4. Limitations

- **Association, not causation.** This is a cross-sectional survey. That short sleep or less frequent toothbrushing is associated with higher risk does not mean it causes it. Many of these variables probably reflect socioeconomic status or family organisation.
- **Shared informant.** The parent who answers the SDQ also reports the child's perceived health, habits and healthcare use. Part of the signal may be that adult's perception or response style rather than the child's actual condition.
- **Residual leakage through healthcare use.** Explicit mental-health variables are removed, but specialist and speech-therapist visits may capture children who are already being assessed for developmental or behavioural difficulties. This inflates performance relative to real screening of children with no prior contact with the health system. A variant without healthcare-use variables would be a useful check.
- **The target is a screening score, not a diagnosis.** TDS ≥ 14 indicates risk on a screening instrument; it is not equivalent to a diagnosed disorder.
- **Survey weights.** `FACTORMENOR` is used for prevalence but not for training or evaluation. The metrics describe the sample, not the Spanish child population.
- **Sample size.** 2,731 children and 327 positives in total. Differences between models are within statistical noise.
- **External validity.** A single survey wave (2023) and a single train/test split. There is no temporal or external validation.

---

## 5. How to reproduce

```bash
python -m venv venv
venv\Scripts\activate            # Windows (on Linux/macOS: source venv/bin/activate)
python -m pip install -r requirements.txt
# Place the microdata and record designs in data/
python tune.py                   # optional: Optuna with train-only CV, writes reports/best_params.json
python run_experiments.py        # CV, test evaluation, reports and charts in reports/
```

The notebook [`notebooks/mental_health_minors.ipynb`](notebooks/mental_health_minors.ipynb) runs the same steps with the same functions.

## 6. Project structure

```text
├── data/                     # INE microdata (not versioned)
├── src/
│   ├── codebook.py           # Reads the record designs (non-response codes, descriptions)
│   ├── data_loader.py        # Loading, SDQ target, cleaning, leakage removal, engineered features
│   ├── models.py             # Pipelines and models (preprocessing fitted on train only)
│   ├── evaluate.py           # CV with out-of-fold predictions, thresholds, test evaluation, bootstrap
│   └── labels.py             # English feature labels verified against the record design
├── notebooks/mental_health_minors.ipynb
├── reports/                  # results.md, metrics_summary.json, charts, best_params.json
├── tune.py                   # Hyperparameter search (train only)
├── run_experiments.py        # Full pipeline
└── requirements.txt
```

## 7. License

The code is released under the [MIT License](LICENSE). The ESdE 2023 microdata are not part of this repository and remain subject to the terms of use of the Spanish Ministry of Health and INE.
