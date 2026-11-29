"""
Model and pipeline definitions.

- All imputation and encoding happen inside each pipeline, so they are fitted on the
  training data of each fold only.
- Tuned hyperparameters are read from reports/best_params.json, written by tune.py
  (Optuna with train-only cross-validation). If the file does not exist, sensible
  defaults are used and the model name says so.
- LightGBM and XGBoost are optional: if they are not installed, the pipeline runs without them.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None
try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

# Nominal (unordered) variables: treated as categorical
NOMINAL_CATEGORICAL_COLS = ["CCAA", "RP_1", "RP_2", "RP_3", "RP_4", "L7m", "A11", "A12"]

# Baseline model: demographic variables only
BASELINE_COLS = ["EDADm", "SEXOm", "CCAA"]

DEFAULT_PARAMS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "reports", "best_params.json")


def _present(cols):
    """ColumnTransformer selector: only the columns present in the DataFrame."""
    return lambda df: [c for c in cols if c in df.columns]


def _absent(cols):
    return lambda df: [c for c in df.columns if c not in cols]


class CategoryCaster(BaseEstimator, TransformerMixin):
    """Cast nominal columns to 'category' using the categories learned in fit."""

    def __init__(self, cat_cols=None):
        self.cat_cols = cat_cols

    def fit(self, X, y=None):
        cols = self.cat_cols if self.cat_cols is not None else NOMINAL_CATEGORICAL_COLS
        self.categories_ = {c: sorted(X[c].dropna().unique()) for c in cols if c in X.columns}
        return self

    def transform(self, X):
        X = X.copy()
        for c, cats in self.categories_.items():
            X[c] = pd.Categorical(X[c], categories=cats)
        return X


class CategoricalLGBMClassifier(ClassifierMixin, BaseEstimator):
    """
    LightGBM with native categorical splits. LightGBM parameters are passed as a dict
    (lgbm_params) so that sklearn.clone() keeps them during cross-validation.
    """

    def __init__(self, cat_cols=None, lgbm_params=None):
        self.cat_cols = cat_cols
        self.lgbm_params = lgbm_params

    def fit(self, X, y):
        self.caster_ = CategoryCaster(self.cat_cols).fit(X)
        self.model_ = lgb.LGBMClassifier(**(self.lgbm_params or {}))
        self.model_.fit(self.caster_.transform(X), y)
        self.classes_ = self.model_.classes_
        return self

    def transform_for_model(self, X):
        return self.caster_.transform(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(self.caster_.transform(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class SoftVotingEnsemble(ClassifierMixin, BaseEstimator):
    """(Weighted) average of the probabilities of several models. Equal weights by default."""

    def __init__(self, estimators=None, weights=None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        self.fitted_ = [clone(est).fit(X, y) for _, est in self.estimators]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        probs = np.column_stack([m.predict_proba(X)[:, 1] for m in self.fitted_])
        w = np.ones(probs.shape[1]) if self.weights is None else np.asarray(self.weights, float)
        p = probs @ (w / w.sum())
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_sklearn_preprocessor(scale=False, cat_cols=NOMINAL_CATEGORICAL_COLS):
    """Imputation (median + missing indicator) and one-hot encoding of nominals, fitted on train."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)),
        ]), _present(cat_cols)),
        ("num", Pipeline(num_steps), _absent(cat_cols)),
    ], verbose_feature_names_out=False)


def load_best_params(path=DEFAULT_PARAMS_PATH):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def build_lightgbm(params=None, random_state=42):
    base = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7)
    base.update(params or {})
    base.update(class_weight="balanced", random_state=random_state, verbose=-1, n_jobs=1)
    return CategoricalLGBMClassifier(cat_cols=NOMINAL_CATEGORICAL_COLS, lgbm_params=base)


def build_xgboost(params=None, scale_pos=7.3, random_state=42):
    base = dict(n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=3,
                subsample=0.8, colsample_bytree=0.7)
    base.update(params or {})
    base.update(scale_pos_weight=scale_pos, random_state=random_state, eval_metric="aucpr", n_jobs=1)
    return Pipeline([
        ("prep", make_sklearn_preprocessor(scale=False)),
        ("clf", xgb.XGBClassifier(**base)),
    ])


def build_random_forest(params=None, random_state=42):
    base = dict(n_estimators=500, max_depth=10, min_samples_leaf=4, max_features="sqrt")
    base.update(params or {})
    base.update(class_weight="balanced", random_state=random_state, n_jobs=-1)
    return Pipeline([
        ("prep", make_sklearn_preprocessor(scale=False)),
        ("clf", RandomForestClassifier(**base)),
    ])


def get_models(random_state=42, scale_pos=7.3, params_path=DEFAULT_PARAMS_PATH):
    """
    Return {name: estimator}. No model is fitted here: all are trained inside
    cross-validation and then on the full training set.
    """
    best = load_best_params(params_path)
    tag = lambda key: "tuned" if key in best else "default params"

    models = {}

    # 0. Baseline: logistic regression with age, sex and region only
    models["Baseline: LogReg (age, sex, region)"] = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
             ["SEXOm", "CCAA"]),
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), ["EDADm"]),
        ])),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])

    # 1. L2 logistic regression with all features
    models["Logistic Regression (L2)"] = Pipeline([
        ("prep", make_sklearn_preprocessor(scale=True)),
        ("clf", LogisticRegression(class_weight="balanced", C=0.05, max_iter=5000)),
    ])

    # 2. Random Forest
    rf = build_random_forest(best.get("random_forest"), random_state)
    models[f"Random Forest ({tag('random_forest')})"] = rf

    # 3. HistGradientBoosting (native categoricals from dtype)
    models["HistGradientBoosting (default params)"] = Pipeline([
        ("cast", CategoryCaster(NOMINAL_CATEGORICAL_COLS)),
        ("clf", HistGradientBoostingClassifier(
            categorical_features="from_dtype", class_weight="balanced", learning_rate=0.05,
            max_iter=300, max_depth=4, l2_regularization=1.0, early_stopping=False,
            random_state=random_state)),
    ])

    ensemble_members = [("rf", rf)]

    # 4. LightGBM
    if lgb is not None:
        lgbm = build_lightgbm(best.get("lightgbm"), random_state)
        models[f"LightGBM ({tag('lightgbm')})"] = lgbm
        ensemble_members.insert(0, ("lgbm", lgbm))

    # 5. XGBoost
    if xgb is not None:
        xgbm = build_xgboost(best.get("xgboost"), scale_pos, random_state)
        models[f"XGBoost ({tag('xgboost')})"] = xgbm
        ensemble_members.insert(1, ("xgb", xgbm))

    # 6. Probability ensemble with equal weights (fixed in advance, not tuned on the test set)
    if len(ensemble_members) > 1:
        names = "+".join(n.upper() for n, _ in ensemble_members)
        models[f"Soft-voting ensemble ({names})"] = SoftVotingEnsemble(ensemble_members)

    return models
