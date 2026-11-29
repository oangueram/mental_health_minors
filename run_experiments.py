"""
Pipeline complet: SDQ (salut mental infantil) a partir de l'ESdE 2023.

Ordre de les decisions (cap pas mira el test fins al punt 5):
  1. Càrrega i neteja (codis de no-resposta segons el disseny de registre).
  2. Partició estratificada train/test 80/20.
  3. Selecció de columnes per percentatge d'absents, calculada només amb el train.
  4. Validació creuada 5-fold al train: mètriques, prediccions OOF i llindars de decisió.
     El model que s'explica amb SHAP es tria aquí, pel PR-AUC de CV.
  5. Entrenament amb tot el train i avaluació única al test amb els llindars fixats.
  6. Gràfics i informes a reports/.

Hiperparàmetres: executa abans `python tune.py` (Optuna, només train) per generar
reports/best_params.json. Sense aquest fitxer s'usen valors per defecte.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

from src.codebook import load_codebook
from src.data_loader import (load_and_preprocess_data, select_features, split_data,
                             weighted_prevalence)
from src.evaluate import cross_validate_oof, evaluate_test_set
from src.labels import get_label
from src.models import NOMINAL_CATEGORICAL_COLS, CategoricalLGBMClassifier, get_models

try:
    import shap
except ImportError:  # pragma: no cover
    shap = None

SEED = 42
TARGET_RECALL = 0.75


def _fmt_ci(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def write_results_markdown(path, info, cv_df, test_results):
    lines = [
        "# Results",
        "",
        f"- Minors analysed (ages 4-14, complete SDQ): **{info['n']}**",
        f"- At-risk prevalence (SDQ TDS >= 14): {info['prev']*100:.2f}% unweighted, "
        f"{info['prev_w']*100:.2f}% weighted with `FACTORMENOR`",
        f"- Train / test: {info['n_train']} / {info['n_test']} "
        f"({info['pos_test']} positive cases in test)",
        f"- Predictors after train-only missingness filter: {info['n_features']}",
        f"- Hyperparameters: {info['params_source']}",
        "",
        "## 5-fold cross-validation (train only)",
        "",
        "| Model | CV ROC-AUC | CV PR-AUC | Threshold best F1 (OOF) | Threshold recall >= 75% (OOF) |",
        "|---|---|---|---|---|",
    ]
    for name, r in cv_df.iterrows():
        lines.append(f"| {name} | {r.CV_ROC_AUC_Mean:.3f} ± {r.CV_ROC_AUC_Std:.3f} | "
                     f"{r.CV_PR_AUC_Mean:.3f} ± {r.CV_PR_AUC_Std:.3f} | {r.Th_Best_F1:.2f} | "
                     f"{r.Th_Screening:.2f} |")
    lines += [
        "",
        "## Held-out test set (evaluated once, thresholds fixed beforehand on OOF predictions)",
        "",
        f"Random-classifier PR-AUC = prevalence in test = {info['pos_test']/info['n_test']:.3f}. "
        "Intervals are 95% stratified bootstrap CIs (2,000 resamples).",
        "",
        "| Model | ROC-AUC [95% CI] | PR-AUC [95% CI] | Best-F1 thr.: P / R / F1 | "
        "Screening thr.: Recall / Precision / % flagged |",
        "|---|---|---|---|---|",
    ]
    for name, r in test_results.items():
        f1, sc = r["OOF_Best_F1"], r["OOF_Screening"]
        lines.append(
            f"| {name} | {r['ROC_AUC']:.3f} {_fmt_ci(r['ROC_AUC_CI95'])} | "
            f"{r['PR_AUC']:.3f} {_fmt_ci(r['PR_AUC_CI95'])} | "
            f"{f1['Precision']:.2f} / {f1['Recall']:.2f} / {f1['F1']:.2f} | "
            f"{sc['Recall']:.2f} / {sc['Precision']:.2f} / {sc['Flagged_Pct']*100:.0f}% |")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def plot_curves(path, test_probs, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for name, p in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        style = "--" if name.startswith("Baseline") else "-"
        axes[0].plot(fpr, tpr, style, lw=1.8, label=f"{name} (AUC = {roc_auc_score(y_test, p):.3f})")
        axes[1].plot(rec, prec, style, lw=1.8,
                     label=f"{name} (AP = {average_precision_score(y_test, p):.3f})")
    axes[0].plot([0, 1], [0, 1], color="grey", lw=1, alpha=0.6)
    axes[0].set(title="ROC curve (held-out test)", xlabel="False positive rate",
                ylabel="True positive rate (recall)")
    axes[1].axhline(float(np.mean(y_test)), color="grey", lw=1, alpha=0.6,
                    label=f"Prevalence ({np.mean(y_test):.2f})")
    axes[1].set(title="Precision-recall curve (held-out test)", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "upper right", fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def explain_model(name, model, X_test, y_test, reports_dir, codebook, top_n=20):
    """
    Importància de variables del model triat per CV.
    - Amb LightGBM + shap: valors SHAP exactes. La direcció és el signe de la correlació de
      Spearman entre el valor de la variable i el seu valor SHAP (associació, no causalitat).
    - Altrament: importància per permutació (caiguda de PR-AUC) sense direcció.
    """
    rows = []
    use_shap = shap is not None and isinstance(model, CategoricalLGBMClassifier)
    if use_shap:
        try:
            rows = _shap_rows(name, model, X_test, reports_dir, codebook, top_n)
            method, xlabel = "shap", "Mean |SHAP value| (log-odds)"
        except Exception as exc:  # p. ex. incompatibilitat de versions de shap/lightgbm
            print(f"      SHAP failed ({exc!r}); falling back to permutation importance")
            use_shap, rows = False, []
    if not use_shap:
        pi = permutation_importance(model, X_test, y_test, scoring="average_precision",
                                    n_repeats=20, random_state=SEED, n_jobs=-1)
        for i, col in enumerate(X_test.columns):
            rows.append({"feature": col, "importance": float(pi.importances_mean[i]), "rho": np.nan})
        method, xlabel = "permutation", "Mean drop in PR-AUC when permuted"
    return _plot_importance(rows, method, xlabel, name, reports_dir, codebook, top_n)


def _shap_rows(name, model, X_test, reports_dir, codebook, top_n):
    """SHAP exactes de LightGBM; direcció = signe de Spearman(valor de la variable, SHAP)."""
    sv = shap.TreeExplainer(model.model_).shap_values(model.transform_for_model(X_test))
    sv = sv[1] if isinstance(sv, list) else sv
    rows = []
    for i, col in enumerate(X_test.columns):
        rho = np.nan
        if col not in NOMINAL_CATEGORICAL_COLS:
            x = X_test[col].to_numpy(dtype=float)
            ok = ~np.isnan(x)
            if ok.sum() > 10 and np.std(x[ok]) > 0:
                rho = spearmanr(x[ok], sv[ok, i]).correlation
        rows.append({"feature": col, "importance": float(np.abs(sv[:, i]).mean()), "rho": rho})

    plt.figure()
    shap.summary_plot(sv, X_test.astype(float),
                      feature_names=[get_label(c, codebook) for c in X_test.columns],
                      max_display=top_n, show=False)
    plt.title(f"SHAP values - {name} (held-out test)")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "shap_beeswarm.png"), dpi=200, bbox_inches="tight")
    plt.close()
    return rows


def _plot_importance(rows, method, xlabel, name, reports_dir, codebook, top_n):
    df = pd.DataFrame(rows).sort_values("importance", ascending=False)
    df["label"] = [get_label(c, codebook) for c in df["feature"]]

    def direction(r):
        if np.isnan(r):
            return "n/a"
        if abs(r) < 0.1:
            return "mixed"
        return "higher value -> higher predicted risk" if r > 0 else "higher value -> lower predicted risk"

    df["direction"] = df["rho"].apply(direction)
    df.to_csv(os.path.join(reports_dir, "feature_importance.csv"), index=False)

    top = df.head(top_n).iloc[::-1]
    colors = {"higher value -> higher predicted risk": "#c0392b",
              "higher value -> lower predicted risk": "#2471a3",
              "mixed": "#95a5a6", "n/a": "#7f8c8d"}
    plt.figure(figsize=(11, 0.38 * top_n + 1.5))
    plt.barh(top["label"], top["importance"], color=[colors[d] for d in top["direction"]])
    plt.xlabel(xlabel)
    plt.title(f"Top {top_n} predictors - {name}\n(associations in survey data, not causal effects)")
    if method == "shap":
        from matplotlib.patches import Patch
        plt.legend(handles=[Patch(color=c, label=l) for l, c in colors.items() if l != "n/a"],
                   loc="lower right", fontsize=8)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "feature_importance.png"), dpi=200)
    plt.close()
    return df, method


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    reports_dir = os.path.join(base_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    codebook = load_codebook(os.path.abspath(data_dir))

    print("[1/6] Loading and cleaning data...")
    X, y, tds, w = load_and_preprocess_data(data_dir)
    prev, prev_w = float(y.mean()), weighted_prevalence(y, w)
    print(f"      {len(X)} minors | prevalence {prev*100:.2f}% (weighted {prev_w*100:.2f}%)")

    print("[2/6] Stratified 80/20 train/test split...")
    X_train, X_test, y_train, y_test = split_data(X, y, random_state=SEED)

    print("[3/6] Selecting columns by missingness (train only)...")
    cols = select_features(X_train)
    X_train, X_test = X_train[cols], X_test[cols]
    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"      {len(cols)} predictors | train {len(X_train)} ({y_train.sum()} pos) | "
          f"test {len(X_test)} ({y_test.sum()} pos)")

    models = get_models(random_state=SEED, scale_pos=scale_pos)
    params_source = ("tuned with Optuna on train-only CV (reports/best_params.json)"
                     if any("tuned" in n for n in models) else
                     "library-style defaults (run `python tune.py` to tune)")

    print(f"[4/6] 5-fold CV on train ({len(models)} models), OOF thresholds...")
    cv_df, oof, thresholds = cross_validate_oof(models, X_train, y_train, n_splits=5,
                                                random_state=SEED, target_recall=TARGET_RECALL)
    print(cv_df.round(3).to_string())

    print("[5/6] Single evaluation on the held-out test set...")
    test_results, test_probs, fitted = evaluate_test_set(models, thresholds,
                                                         X_train, y_train, X_test, y_test)
    for name, r in test_results.items():
        sc = r["OOF_Screening"]
        print(f"  {name}: ROC-AUC {r['ROC_AUC']:.3f} {_fmt_ci(r['ROC_AUC_CI95'])} | "
              f"PR-AUC {r['PR_AUC']:.3f} {_fmt_ci(r['PR_AUC_CI95'])} | screening thr "
              f"{sc['Threshold']:.2f}: recall {sc['Recall']:.2f}, precision {sc['Precision']:.2f}")

    info = dict(n=len(X), prev=prev, prev_w=prev_w, n_train=len(X_train), n_test=len(X_test),
                pos_test=int(y_test.sum()), n_features=len(cols), params_source=params_source)
    with open(os.path.join(reports_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"info": info, "cv": cv_df.to_dict(orient="index"), "test": test_results},
                  f, indent=2)
    write_results_markdown(os.path.join(reports_dir, "results.md"), info, cv_df, test_results)

    print("[6/6] Charts...")
    plot_curves(os.path.join(reports_dir, "model_performance_curves.png"), test_probs, y_test)

    # Model a explicar: el millor PR-AUC de CV entre els models individuals (no l'ensemble ni el baseline)
    candidates = cv_df.drop(index=[n for n in cv_df.index
                                   if n.startswith(("Baseline", "Soft-voting"))])
    explain_name = candidates["CV_PR_AUC_Mean"].idxmax()
    _, method = explain_model(explain_name, fitted[explain_name], X_test, y_test,
                              reports_dir, codebook)
    print(f"      Feature importance ({method}) for: {explain_name}")
    print(f"Done. See {os.path.join(reports_dir, 'results.md')}")


if __name__ == "__main__":
    main()
