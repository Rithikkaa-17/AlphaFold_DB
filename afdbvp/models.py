"""Heterogeneous base learners + leakage-safe stacking + isotonic calibration + Mondrian conformal prediction."""
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.isotonic import IsotonicRegression


def base_models(seed=0, fast=False):
    n_est = 120 if fast else 600
    it = 120 if fast else 400
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "LR": make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")),
        "RF": make_pipeline(imp(), RandomForestClassifier(n_estimators=n_est, min_samples_leaf=3, max_features="sqrt",
                                                           class_weight="balanced_subsample", n_jobs=-1, random_state=seed)),
        "ET": make_pipeline(imp(), ExtraTreesClassifier(n_estimators=n_est, min_samples_leaf=3, max_features="sqrt",
                                                         class_weight="balanced_subsample", n_jobs=-1, random_state=seed)),
        "HGB": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=it, l2_regularization=1.0,
                                              class_weight="balanced", early_stopping=True, validation_fraction=0.15,
                                              random_state=seed),
        "MLP": make_pipeline(imp(), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2,
                                                                     early_stopping=True, max_iter=500, random_state=seed)),
    }


def _logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class GroupStack:
    """Out-of-fold stacking with protein-grouped inner CV, isotonic calibration and class-conditional conformal sets."""

    def __init__(self, models, n_inner=5, alpha=0.10, seed=0):
        self.models, self.n_inner, self.alpha, self.seed = models, n_inner, alpha, seed
        self.names = list(models)

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, groups):
        n, M = len(y), len(self.names)
        oof = np.zeros((n, M))
        cv = StratifiedGroupKFold(n_splits=self.n_inner, shuffle=True, random_state=self.seed)
        for tr, va in cv.split(X, y, groups):
            for k, nm in enumerate(self.names):
                oof[va, k] = clone(self.models[nm]).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        Z = _logit(oof)
        self.meta = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y)
        p_raw = self.meta.predict_proba(Z)[:, 1]
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p_raw, y)
        p_cal = np.clip(self.iso.predict(p_raw), 1e-3, 1 - 1e-3)
        self.oof_base, self.oof_cal = oof, p_cal
        # decision threshold maximising MCC on out-of-fold calibrated scores
        grid = np.linspace(0.05, 0.95, 91)
        mccs = [_mcc(y, (p_cal >= t).astype(int)) for t in grid]
        self.threshold = float(grid[int(np.argmax(mccs))])
        # Mondrian (class-conditional) conformal quantiles: score = 1 - P(true class)
        self.q = {}
        for c in (0, 1):
            s = np.sort((1 - p_cal[y == 1]) if c == 1 else p_cal[y == 0])
            k = int(np.ceil((len(s) + 1) * (1 - self.alpha)))
            self.q[c] = s[k - 1] if 0 < k <= len(s) else np.inf
        self.fitted_ = {nm: clone(self.models[nm]).fit(X, y) for nm in self.names}
        return self

    # ------------------------------------------------------------------ predict
    def predict_base(self, X):
        return np.column_stack([self.fitted_[nm].predict_proba(X)[:, 1] for nm in self.names])

    def predict_raw(self, X):
        return self.meta.predict_proba(_logit(self.predict_base(X)))[:, 1]

    def predict_proba(self, X):
        return np.clip(self.iso.predict(self.predict_raw(X)), 1e-3, 1 - 1e-3)

    def predict_set(self, X):
        p1 = self.predict_proba(X)
        in1 = (1 - p1) <= self.q[1]
        in0 = p1 <= self.q[0]  # score for class 0 is 1-(1-p1)=p1
        return np.column_stack([in0, in1])

    def meta_weights(self):
        return dict(zip(self.names, self.meta.coef_.ravel().round(4)))


def _mcc(y, yh):
    tp = ((y == 1) & (yh == 1)).sum(); tn = ((y == 0) & (yh == 0)).sum()
    fp = ((y == 0) & (yh == 1)).sum(); fn = ((y == 1) & (yh == 0)).sum()
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den
