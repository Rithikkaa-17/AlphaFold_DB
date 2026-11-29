"""Evaluation metrics and protein-cluster bootstrap statistics."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, balanced_accuracy_score


def mcc(y, yh):
    tp = ((y == 1) & (yh == 1)).sum(); tn = ((y == 0) & (yh == 0)).sum()
    fp = ((y == 0) & (yh == 1)).sum(); fn = ((y == 1) & (yh == 0)).sum()
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else float((tp * tn - fp * fn) / den)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def calibration_bins(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = [dict(bin=b, mean_pred=p[idx == b].mean(), frac_pos=y[idx == b].mean(), n=int((idx == b).sum()))
            for b in range(bins) if (idx == b).any()]
    return pd.DataFrame(rows)


def score_all(y, p, thr=0.5):
    y = np.asarray(y); p = np.asarray(p)
    yh = (p >= thr).astype(int)
    return dict(AUROC=roc_auc_score(y, p), AUPRC=average_precision_score(y, p), MCC=mcc(y, yh),
                BalAcc=balanced_accuracy_score(y, yh), Brier=brier_score_loss(y, p), ECE=ece(y, p))


def cluster_bootstrap(df, group_col, fn, n_boot=1000, seed=0):
    """Resample whole proteins (clusters) with replacement; return array of fn(sample)."""
    rng = np.random.default_rng(seed)
    groups = df[group_col].unique()
    parts = {g: d for g, d in df.groupby(group_col)}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        s = pd.concat([parts[g] for g in pick], ignore_index=True)
        if s["y"].nunique() < 2:
            continue
        out.append(fn(s))
    return np.array(out)


def ci(a, lo=2.5, hi=97.5):
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))
