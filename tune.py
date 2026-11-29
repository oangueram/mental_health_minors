"""
Optimització bayesiana d'hiperparàmetres (Optuna).

Fa servir NOMÉS el conjunt d'entrenament (la mateixa partició que run_experiments.py) i
maximitza el PR-AUC mitjà en validació creuada estratificada de 5 plecs. El test no es toca.
Desa els millors paràmetres a reports/best_params.json, que després llegeix src/models.py.

Ús:
    python tune.py                      # 100 intents per model
    python tune.py --trials 50 --models lightgbm random_forest
"""
import argparse
import json
import os

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from src.data_loader import load_and_preprocess_data, select_features, split_data
from src.models import (DEFAULT_PARAMS_PATH, build_lightgbm, build_random_forest,
                        build_xgboost, lgb, xgb)

SEED = 42


def search_space(name, trial):
    if name == "lightgbm":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 800),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 4, 64),
            max_depth=trial.suggest_int("max_depth", 2, 8),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            cat_smooth=trial.suggest_float("cat_smooth", 1.0, 50.0, log=True),
        )
    if name == "xgboost":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 800),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            max_depth=trial.suggest_int("max_depth", 2, 7),
            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )
    if name == "random_forest":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
            max_depth=trial.suggest_int("max_depth", 3, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 30),
            max_features=trial.suggest_float("max_features", 0.05, 0.6),
        )
    raise ValueError(name)


# Configuració per defecte de src/models.py, provada com a primer intent perquè
# l'afinament mai acabi amb un resultat pitjor que el punt de partida.
DEFAULT_TRIALS = {
    "lightgbm": dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                     subsample=0.8, colsample_bytree=0.7),
    "xgboost": dict(n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=3.0,
                    subsample=0.8, colsample_bytree=0.7),
    "random_forest": dict(n_estimators=500, max_depth=10, min_samples_leaf=4, max_features=0.084),
}


def build(name, params, scale_pos):
    if name == "lightgbm":
        return build_lightgbm(params, SEED)
    if name == "xgboost":
        return build_xgboost(params, scale_pos, SEED)
    return build_random_forest(params, SEED)


def cv_pr_auc(model, X, y, folds):
    scores = []
    for tr, va in folds:
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        scores.append(average_precision_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(scores))


def main():
    available = ["random_forest"] + (["lightgbm"] if lgb else []) + (["xgboost"] if xgb else [])
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--models", nargs="+", default=available, choices=available)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    X, y, _, _ = load_and_preprocess_data(os.path.join(base_dir, "data"))
    X_train, _, y_train, _ = split_data(X, y, random_state=SEED)  # el test es descarta aquí
    X_train = X_train[select_features(X_train)]
    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_train, y_train))

    results = {}
    if os.path.exists(DEFAULT_PARAMS_PATH):
        with open(DEFAULT_PARAMS_PATH, encoding="utf-8") as f:
            results = json.load(f)

    for name in args.models:
        print(f"\n=== Tuning {name} ({args.trials} trials, 5-fold CV PR-AUC on train only) ===")
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
        study.enqueue_trial(DEFAULT_TRIALS[name], skip_if_exists=True)
        study.optimize(lambda t: cv_pr_auc(build(name, search_space(name, t), scale_pos),
                                           X_train, y_train, folds),
                       n_trials=args.trials, show_progress_bar=False)
        print(f"Best CV PR-AUC: {study.best_value:.4f}")
        params = dict(study.best_params)
        if name == "lightgbm":
            params["subsample_freq"] = 1
        results[name] = params
        results.setdefault("_meta", {})[name] = {"cv_pr_auc": study.best_value,
                                                  "n_trials": args.trials}

    os.makedirs(os.path.dirname(DEFAULT_PARAMS_PATH), exist_ok=True)
    with open(DEFAULT_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {DEFAULT_PARAMS_PATH}")


if __name__ == "__main__":
    main()
