"""Layer 1 ML core: SGP4 error model + conformal calibration.

ErrorModel   — per RTN component: a bias model mu_c(x) and a scale model s_c(x)
               (scale trained on out-of-fold residuals, so it is not overconfident).
Conformal    — normalised joint score  S = max_c |e_c - mu_c| / s_c.
               Interval: e_c in mu_c ± q * s_c for all c, simultaneously.
  * SplitConformal     : one quantile from a calibration window.
  * MondrianConformal  : separate quantile per storm class known at epoch.
  * AdaptiveConformal  : ACI (Gibbs & Candès 2021) run online in time order with
                         DELAYED feedback — a pair's error is only revealed at its
                         target time, so updates are applied when it is known.
"""
from __future__ import annotations

import heapq

import lightgbm as lgb
import numpy as np
import pandas as pd

COMPONENTS = ["R", "T", "N"]
ELEMENT_FEATS = [
    "horizon_days", "prev_gap_days", "bstar_change", "bstar", "ecc", "incl_deg",
    "mean_motion_revday", "ndot", "perigee_alt_km", "apogee_alt_km",
]
SW_FEATS = ["ap_now", "ap_max_24h", "ap_mean_72h", "kp_max_24h", "f107", "f107_81"]
ORACLE_FEATS = ["win_ap_max", "win_ap_mean"]
FORECAST_FEATS = ["fc_kp_max"]
EPS = 1e-3  # km


def _lgb(seed, **kw):
    p = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=seed,
             verbose=-1)
    p.update(kw)
    return lgb.LGBMRegressor(**p)


class ErrorModel:
    def __init__(self, use_space_weather=True, use_forecast=False, use_oracle=False,
                 n_folds=5, seed=0):
        self.features = ELEMENT_FEATS + (SW_FEATS if use_space_weather else []) \
            + (FORECAST_FEATS if use_forecast else []) + (ORACLE_FEATS if use_oracle else [])
        self.n_folds, self.seed = n_folds, seed
        self.mu, self.sc = {}, {}

    def fit(self, df: pd.DataFrame) -> "ErrorModel":
        X = df[self.features]
        # time-blocked folds (contiguous) so OOF residuals are honest
        fold = np.minimum((np.arange(len(df)) * self.n_folds) // len(df), self.n_folds - 1)
        oof_pred = {}
        for c in COMPONENTS:
            y = df[f"err_{c}"].values
            oof = np.zeros(len(df))
            for k in range(self.n_folds):
                tr, te = fold != k, fold == k
                m = _lgb(self.seed, objective="huber", alpha=1.0).fit(X[tr], y[tr])
                oof[te] = m.predict(X[te])
            self.mu[c] = _lgb(self.seed, objective="huber", alpha=1.0).fit(X, y)
            log_abs = np.log(np.abs(y - oof) + EPS)
            self.sc[c] = _lgb(self.seed + 1).fit(X, log_abs)
            # OOF scale too -> honest out-of-fold conformity scores on the training set
            oof_s = np.zeros(len(df))
            for k in range(self.n_folds):
                tr, te = fold != k, fold == k
                oof_s[te] = np.exp(_lgb(self.seed + 1).fit(X[tr], log_abs[tr]).predict(X[te])) + EPS
            oof_pred[f"mu_{c}"], oof_pred[f"s_{c}"] = oof, oof_s
        self.oof_pred = pd.DataFrame(oof_pred, index=df.index)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features]
        out = {}
        for c in COMPONENTS:
            out[f"mu_{c}"] = self.mu[c].predict(X)
            out[f"s_{c}"] = np.exp(self.sc[c].predict(X)) + EPS
        return pd.DataFrame(out, index=df.index)


def scores(df: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    z = [np.abs(df[f"err_{c}"].values - pred[f"mu_{c}"].values) / pred[f"s_{c}"].values
         for c in COMPONENTS]
    return np.max(np.vstack(z), axis=0)


def conformal_q(s: np.ndarray, alpha: float) -> float:
    n = len(s)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(s)[k - 1])


class SplitConformal:
    def __init__(self, alpha=0.05):
        self.alpha = alpha

    def fit(self, cal_scores, cal_df=None):
        self.q = conformal_q(cal_scores, self.alpha)
        return self

    def quantiles(self, df):
        return np.full(len(df), self.q)


class MondrianConformal:
    def __init__(self, alpha=0.05, min_count=50, group_col="storm_class"):
        self.alpha, self.min_count, self.col = alpha, min_count, group_col

    def fit(self, cal_scores, cal_df):
        g = cal_df[self.col].values
        self.pooled = conformal_q(cal_scores, self.alpha)
        self.q = {}
        for k in np.unique(g):
            s = cal_scores[g == k]
            if len(s) >= self.min_count:
                self.q[k] = conformal_q(s, self.alpha)
        # monotone: a stormier class never gets a smaller quantile than a calmer one
        return self

    def quantiles(self, df):
        # class k uses the max quantile over calibrated classes <= k (monotone in storm
        # severity); classes never seen in calibration fall back to that running max,
        # which is exactly where static calibration can break — see AdaptiveConformal.
        out = []
        for k in df[self.col].values:
            cands = [v for kk, v in self.q.items() if kk <= k]
            out.append(max(cands) if cands else self.pooled)
        return np.array(out)


class AdaptiveConformal:
    """Online ACI with delayed label reveal; rolling score memory."""

    def __init__(self, alpha=0.05, gamma=0.01, window=20000):
        self.alpha, self.gamma, self.window = alpha, gamma, window

    def fit(self, cal_scores, cal_df=None):
        self.mem = list(cal_scores[-self.window:])
        return self

    def run(self, df: pd.DataFrame, test_scores: np.ndarray) -> np.ndarray:
        """df sorted by epoch. Returns the quantile used for each row."""
        issue = pd.to_datetime(df["epoch"]).values
        reveal = pd.to_datetime(df["target_time"]).values
        alpha_t, pending, qs = self.alpha, [], np.empty(len(df))
        mem = np.array(self.mem)
        for i in range(len(df)):
            changed = False
            while pending and pending[0][0] <= issue[i]:
                _, j, q_used = heapq.heappop(pending)
                err = float(test_scores[j] > q_used)
                alpha_t = float(np.clip(alpha_t + self.gamma * (self.alpha - err), 1e-4, 0.5))
                self.mem.append(test_scores[j])
                changed = True
            if changed:
                self.mem = self.mem[-self.window:]
                mem = np.array(self.mem)
            qs[i] = conformal_q(mem, alpha_t)
            heapq.heappush(pending, (reveal[i], i, qs[i]))
        return qs


def intervals(pred: pd.DataFrame, q: np.ndarray) -> pd.DataFrame:
    out = {}
    for c in COMPONENTS:
        half = q * pred[f"s_{c}"].values
        out[f"lo_{c}"] = pred[f"mu_{c}"].values - half
        out[f"hi_{c}"] = pred[f"mu_{c}"].values + half
        out[f"halfwidth_{c}"] = half
    return pd.DataFrame(out, index=pred.index)
