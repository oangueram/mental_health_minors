"""
Model evaluation.

Principle: the test set is used only once, at the end, after all decisions have been made.
Decision thresholds are chosen on out-of-fold (OOF) training predictions and applied
unchanged to the test set.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


def choose_thresholds(y_true, y_prob, target_recall=0.75):
    """Threshold that maximises F1, and the highest threshold with recall >= target_recall."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns one more point than thresholds; the last point has none
    precisions, recalls = precisions[:-1], recalls[:-1]
    f1 = 2 * precisions * recalls / np.clip(precisions + recalls, 1e-12, None)
    best_f1_th = float(thresholds[np.argmax(f1)])
    ok = np.where(recalls >= target_recall)[0]
    screen_th = float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])
    return {"Best_F1": best_f1_th, "Screening": screen_th}


def cross_validate_oof(models, X_train, y_train, n_splits=5, random_state=42, target_recall=0.75):
    """
    Stratified cross-validation on the training set only. Returns:
      - a table with per-fold ROC-AUC and PR-AUC (mean and std),
      - each model's OOF predictions,
      - thresholds chosen on the OOF predictions.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(cv.split(X_train, y_train))
    summary, oof_preds, thresholds = {}, {}, {}

    for name, model in models.items():
        oof = np.zeros(len(y_train))
        roc, pr = [], []
        for tr, va in folds:
            m = clone(model).fit(X_train.iloc[tr], y_train.iloc[tr])
            p = m.predict_proba(X_train.iloc[va])[:, 1]
            oof[va] = p
            roc.append(roc_auc_score(y_train.iloc[va], p))
            pr.append(average_precision_score(y_train.iloc[va], p))
        oof_preds[name] = oof
        thresholds[name] = choose_thresholds(y_train, oof, target_recall)
        summary[name] = {
            "CV_ROC_AUC_Mean": np.mean(roc), "CV_ROC_AUC_Std": np.std(roc),
            "CV_PR_AUC_Mean": np.mean(pr), "CV_PR_AUC_Std": np.std(pr),
            "Th_Best_F1": thresholds[name]["Best_F1"], "Th_Screening": thresholds[name]["Screening"],
        }
    return pd.DataFrame(summary).T, oof_preds, thresholds


def _threshold_metrics(y_true, y_prob, th):
    y_pred = (y_prob >= th).astype(int)
    return {
        "Threshold": float(th),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Bal_Acc": balanced_accuracy_score(y_true, y_pred),
        "Flagged_Pct": float(y_pred.mean()),
        "Confusion_Matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def bootstrap_ci(y_true, y_prob, metric, n_boot=2000, alpha=0.05, random_state=42):
    """Percentile confidence interval (stratified bootstrap) of a test-set metric."""
    rng = np.random.default_rng(random_state)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        stats.append(metric(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def evaluate_test_set(models, thresholds, X_train, y_train, X_test, y_test):
    """
    Fit each model on the full training set and evaluate it ONCE on the test set with the
    thresholds fixed beforehand (OOF). Returns metrics, probabilities and fitted models.
    """
    results, test_probs, fitted = {}, {}, {}
    for name, model in models.items():
        m = clone(model).fit(X_train, y_train)
        p = m.predict_proba(X_test)[:, 1]
        fitted[name], test_probs[name] = m, p
        results[name] = {
            "ROC_AUC": roc_auc_score(y_test, p),
            "ROC_AUC_CI95": bootstrap_ci(y_test, p, roc_auc_score),
            "PR_AUC": average_precision_score(y_test, p),
            "PR_AUC_CI95": bootstrap_ci(y_test, p, average_precision_score),
            "Default_Th_0.5": _threshold_metrics(y_test, p, 0.5),
            "OOF_Best_F1": _threshold_metrics(y_test, p, thresholds[name]["Best_F1"]),
            "OOF_Screening": _threshold_metrics(y_test, p, thresholds[name]["Screening"]),
        }
    return results, test_probs, fitted
