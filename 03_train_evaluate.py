#!/usr/bin/env python3
"""Step 3 - nested, protein-grouped evaluation of the stacked ensemble, baselines, ablations,
calibration, conformal prediction, grouped permutation importance and cluster-bootstrap statistics.

    python 03_train_evaluate.py --features data/features.csv.gz --out results --repeats 3
Use --fast for a quick smoke run.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from afdbvp.features import feature_columns, feature_groups
from afdbvp.models import base_models, GroupStack
from afdbvp import metrics as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.csv.gz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--n-perm", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.features)
    cols = [c for c in feature_columns(df) if df[c].nunique(dropna=True) > 1]  # drop empty/constant columns (e.g. no PAE files)
    dropped = sorted(set(feature_columns(df)) - set(cols))
    if dropped:
        print("dropping empty/constant features:", dropped)
    groups = feature_groups(cols)
    X_all, y_all, g_all = df[cols].values.astype(float), df["y"].values.astype(int), df["acc"].values
    print(f"{len(df)} variants, {df['acc'].nunique()} proteins, {len(cols)} features, pathogenic={y_all.mean():.3f}")
    json.dump({k: v for k, v in groups.items()}, open(f"{a.out}/feature_groups.json", "w"), indent=1)

    ablations = {
        "confidence only": ["conf"], "substitution only": ["sub"], "geometry only": ["geo"], "graph only": ["graph"],
        "substitution + confidence": ["sub", "conf"], "substitution + confidence + geometry": ["sub", "conf", "geo"],
        "all without protein-level": ["conf", "geo", "graph", "sub"], "all features": ["conf", "geo", "graph", "sub", "prot"],
    }
    col_idx = {c: i for i, c in enumerate(cols)}
    pred_rows, abl_rows, imp_rows, w_rows = [], [], [], []
    for rep in range(a.repeats):
        cv = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed + rep)
        for fold, (tr, te) in enumerate(cv.split(X_all, y_all, g_all)):
            print(f"repeat {rep} fold {fold}: train {len(tr)} / test {len(te)}", flush=True)
            st = GroupStack(base_models(a.seed + rep, a.fast), n_inner=5 if not a.fast else 3, alpha=a.alpha,
                            seed=a.seed + rep).fit(X_all[tr], y_all[tr], g_all[tr])
            bp, praw, p, sets = st.predict_base(X_all[te]), st.predict_raw(X_all[te]), st.predict_proba(X_all[te]), st.predict_set(X_all[te])
            r = pd.DataFrame({"variant_id": df["variant_id"].values[te], "acc": g_all[te], "y": y_all[te],
                              "repeat": rep, "fold": fold, "p_stack": p, "p_stack_uncal": praw,
                              "thr": st.threshold, "set_0": sets[:, 0], "set_1": sets[:, 1]})
            for k, nm in enumerate(st.names):
                r[f"p_{nm}"] = bp[:, k]
            # single-feature baselines (direction fixed a priori: higher pLDDT -> more likely pathogenic,
            # lower BLOSUM62 -> more likely pathogenic, lower RSA -> more likely pathogenic)
            r["p_base_plddt"] = df["conf_plddt"].values[te] / 100.0
            r["p_base_blosum"] = -df["sub_blosum62"].values[te]
            r["p_base_rsa"] = -df["geo_rsa"].values[te]
            pred_rows.append(r)
            w_rows.append(dict(repeat=rep, fold=fold, **st.meta_weights()))
            # feature-group ablations with the HGB learner (same folds)
            for name, gl in ablations.items():
                ci_ = [col_idx[c] for g in gl for c in groups.get(g, [])]
                m = clone(base_models(a.seed + rep, a.fast)["HGB"]).fit(X_all[tr][:, ci_], y_all[tr])
                abl_rows.append(dict(repeat=rep, fold=fold, setting=name, n_features=len(ci_),
                                     AUROC=roc_auc_score(y_all[te], m.predict_proba(X_all[te][:, ci_])[:, 1])))
            # grouped permutation importance on the full stack
            base_auc = roc_auc_score(y_all[te], p)
            rng = np.random.default_rng(a.seed + 1000 * rep + fold)
            for gname, gcols in groups.items():
                ci_ = [col_idx[c] for c in gcols]
                drops = []
                for _ in range(a.n_perm):
                    Xp = X_all[te].copy()
                    Xp[:, ci_] = Xp[rng.permutation(len(te))][:, ci_]
                    drops.append(base_auc - roc_auc_score(y_all[te], st.predict_proba(Xp)))
                imp_rows.append(dict(repeat=rep, fold=fold, group=gname, auroc_drop=float(np.mean(drops))))

    P = pd.concat(pred_rows, ignore_index=True)
    P.to_csv(f"{a.out}/predictions.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(f"{a.out}/ablation_folds.csv", index=False)
    pd.DataFrame(imp_rows).to_csv(f"{a.out}/importance_folds.csv", index=False)
    pd.DataFrame(w_rows).to_csv(f"{a.out}/meta_weights.csv", index=False)

    # ----- per-repeat metrics for every model (mean +- sd over repeats)
    models = ["p_stack", "p_stack_uncal", "p_LR", "p_RF", "p_ET", "p_HGB", "p_MLP", "p_base_plddt", "p_base_blosum", "p_base_rsa"]
    rows = []
    for m in models:
        per = []
        for rep, d in P.groupby("repeat"):
            thr = 0.5 if m != "p_stack" else float(d["thr"].mean())
            per.append(M.score_all(d["y"].values, d[m].values if m not in ("p_base_blosum", "p_base_rsa") else
                                   (d[m] - d[m].min()) / (d[m].max() - d[m].min() + 1e-12), thr))
        pm = pd.DataFrame(per)
        rows.append({"model": m[2:], **{f"{k}": pm[k].mean() for k in pm}, **{f"{k}_sd": pm[k].std(ddof=0) for k in pm}})
    pd.DataFrame(rows).to_csv(f"{a.out}/metrics_by_model.csv", index=False)

    # ----- averaged-over-repeats predictions: cluster bootstrap CIs and paired tests
    avg = P.groupby(["variant_id", "acc", "y"], as_index=False)[[c for c in P.columns if c.startswith("p_")]].mean()
    boot = {}
    for m in ["p_stack", "p_HGB", "p_RF", "p_base_plddt", "p_base_blosum"]:
        b = M.cluster_bootstrap(avg, "acc", lambda s, m=m: roc_auc_score(s["y"], s[m]), a.n_boot, a.seed)
        boot[m[2:]] = dict(AUROC=float(roc_auc_score(avg["y"], avg[m])), ci=M.ci(b))
    for other in ["p_HGB", "p_RF", "p_base_plddt", "p_base_blosum"]:
        b = M.cluster_bootstrap(avg, "acc", lambda s, o=other: roc_auc_score(s["y"], s["p_stack"]) - roc_auc_score(s["y"], s[o]),
                                a.n_boot, a.seed)
        boot[f"delta_stack_minus_{other[2:]}"] = dict(delta=float(np.mean(b)), ci=M.ci(b),
                                                       p_two_sided=float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))))
    json.dump(boot, open(f"{a.out}/bootstrap.json", "w"), indent=1)

    # ----- calibration + conformal (repeat-wise, then averaged)
    cal = M.calibration_bins(avg["y"].values, avg["p_stack"].values)
    cal0 = M.calibration_bins(avg["y"].values, avg["p_stack_uncal"].values)
    cal["kind"], cal0["kind"] = "calibrated", "uncalibrated"
    pd.concat([cal, cal0]).to_csv(f"{a.out}/calibration_bins.csv", index=False)
    cf = []
    for rep, d in P.groupby("repeat"):
        y = d["y"].values; s0, s1 = d["set_0"].values.astype(bool), d["set_1"].values.astype(bool)
        covered = np.where(y == 1, s1, s0)
        cf.append(dict(repeat=rep, target=1 - a.alpha, coverage=covered.mean(),
                       cov_pathogenic=covered[y == 1].mean(), cov_benign=covered[y == 0].mean(),
                       frac_singleton=(s0 ^ s1).mean(), frac_both=(s0 & s1).mean(), frac_empty=(~s0 & ~s1).mean(),
                       acc_singleton=np.where(s1[(s0 ^ s1)], 1, 0).__eq__(y[(s0 ^ s1)]).mean() if (s0 ^ s1).any() else np.nan))
    pd.DataFrame(cf).to_csv(f"{a.out}/conformal.csv", index=False)
    # performance stratified by pLDDT confidence band
    d = P.merge(df[["variant_id", "conf_plddt"]], on="variant_id")
    d["band"] = pd.cut(d["conf_plddt"], [0, 50, 70, 90, 100], labels=["<50", "50-70", "70-90", ">90"])
    sb = []
    for band, s in d.groupby("band", observed=True):
        if s["y"].nunique() == 2:
            sb.append(dict(band=band, n=len(s), AUROC=roc_auc_score(s["y"], s["p_stack"]), frac_pathogenic=s["y"].mean()))
    pd.DataFrame(sb).to_csv(f"{a.out}/performance_by_plddt_band.csv", index=False)
    print("Done. Outputs in", a.out)


if __name__ == "__main__":
    main()
