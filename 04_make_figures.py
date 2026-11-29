#!/usr/bin/env python3
"""Step 4 - result figures (ROC/PR, calibration, ablation, importance, conformal) from results/*.csv.

    python 04_make_figures.py --results results --out figures
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

C = {"stack": "#1F4E79", "HGB": "#2E8B57", "RF": "#E08A00", "ET": "#B8860B", "LR": "#7B3FA0", "plddt": "#C0392B", "blosum": "#7F8C8D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = pd.read_csv(f"{a.results}/predictions.csv")
    avg = P.groupby(["variant_id", "acc", "y"], as_index=False)[[c for c in P.columns if c.startswith("p_")]].mean()
    y = avg["y"].values

    # ROC + PR
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for key, col, lab in [("stack", "p_stack", "Stacked ensemble"), ("HGB", "p_HGB", "Gradient boosting"),
                          ("RF", "p_RF", "Random forest"), ("ET", "p_ET", "Extra-Trees"), ("LR", "p_LR", "Logistic regression"),
                          ("plddt", "p_base_plddt", "pLDDT only"), ("blosum", "p_base_blosum", "BLOSUM62 only")]:
        fpr, tpr, _ = roc_curve(y, avg[col]); pr, rc, _ = precision_recall_curve(y, avg[col])
        ax[0].plot(fpr, tpr, color=C[key], lw=2.2 if key == "stack" else 1.4, label=f"{lab} ({roc_auc_score(y, avg[col]):.3f})")
        ax[1].plot(rc, pr, color=C[key], lw=2.2 if key == "stack" else 1.4, label=f"{lab} ({average_precision_score(y, avg[col]):.3f})")
    ax[0].plot([0, 1], [0, 1], ":", color="grey"); ax[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC (protein-grouped CV)")
    ax[1].axhline(y.mean(), ls=":", color="grey"); ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    for x in ax: x.legend(frameon=False, fontsize=7.5, loc="lower right" if x is ax[0] else "upper right")
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_roc_pr.png", dpi=300); plt.close(fig)

    # calibration
    cb = pd.read_csv(f"{a.results}/calibration_bins.csv")
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], ":", color="grey")
    for kind, col in [("uncalibrated", "#E08A00"), ("calibrated", "#1F4E79")]:
        d = cb[cb.kind == kind]; ax.plot(d.mean_pred, d.frac_pos, "o-", color=col, label=kind.capitalize())
    ax.set(xlabel="Predicted probability", ylabel="Observed pathogenic fraction", title="Reliability diagram"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_calibration.png", dpi=300); plt.close(fig)

    # ablation
    ab = pd.read_csv(f"{a.results}/ablation_folds.csv").groupby("setting")["AUROC"].agg(["mean", "std"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.barh(ab.index, ab["mean"], xerr=ab["std"], color="#2E8B57", alpha=.9, capsize=2)
    ax.set_xlim(max(0.4, ab["mean"].min() - 0.08), min(1.0, ab["mean"].max() + 0.05)); ax.set_xlabel("AUROC (mean +/- sd over folds)")
    ax.set_title("Feature-group ablation (gradient boosting)")
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_ablation.png", dpi=300); plt.close(fig)

    # importance
    im = pd.read_csv(f"{a.results}/importance_folds.csv").groupby("group")["auroc_drop"].agg(["mean", "std"]).sort_values("mean")
    names = {"conf": "AlphaFold confidence", "geo": "3D geometry", "graph": "Contact graph", "sub": "Substitution", "prot": "Protein context"}
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.barh([names.get(i, i) for i in im.index], im["mean"], xerr=im["std"], color="#1F4E79", capsize=2)
    ax.set_xlabel("AUROC drop after permuting group"); ax.set_title("Grouped permutation importance (stack)")
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_importance.png", dpi=300); plt.close(fig)

    # conformal
    cf = pd.read_csv(f"{a.results}/conformal.csv").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    lab = ["Coverage", "Cov. pathogenic", "Cov. benign", "Singleton sets", "Both-class sets"]
    val = [cf.coverage, cf.cov_pathogenic, cf.cov_benign, cf.frac_singleton, cf.frac_both]
    ax.bar(lab, val, color=["#1F4E79", "#C0392B", "#2E8B57", "#E08A00", "#7F8C8D"])
    ax.axhline(cf.target, ls="--", color="k", lw=1); ax.text(4.45, cf.target + .015, "target", ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_title("Mondrian conformal prediction"); plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_conformal.png", dpi=300); plt.close(fig)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
