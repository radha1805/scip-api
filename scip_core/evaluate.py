"""Evaluation: coverage and interval width, stratified by the storm that actually
occurred during the propagation window (window_kp_max), so storm performance is
judged on what happened, not on what was known at epoch."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import COMPONENTS

REGIMES = [("quiet (Kp<5)", 0, 5), ("G1-G2 (5<=Kp<7)", 5, 7), ("G3-G5 (Kp>=7)", 7, 10)]


def report(df: pd.DataFrame, pred: pd.DataFrame, q: np.ndarray, name: str) -> pd.DataFrame:
    covered = np.ones(len(df), bool)
    for c in COMPONENTS:
        half = q * pred[f"s_{c}"].values
        covered &= np.abs(df[f"err_{c}"].values - pred[f"mu_{c}"].values) <= half
    halfT = q * pred["s_T"].values
    rows = []
    kp = df["window_kp_max"].values
    for label, lo, hi in [("all", -1, 99)] + REGIMES:
        m = (kp >= lo) & (kp < hi)
        if m.sum() == 0:
            continue
        rows.append({
            "method": name, "regime": label, "n": int(m.sum()),
            "coverage": covered[m].mean(),
            "median_T_halfwidth_km": float(np.median(halfT[m])),
            "median_abs_T_err_km": float(np.median(np.abs(df["err_T"].values[m]))),
        })
    return pd.DataFrame(rows)


def empirical_baseline(train: pd.DataFrame, test: pd.DataFrame, alpha: float,
                       bins=(0, 0.5, 1, 2, 3, 5, 7.01)) -> pd.DataFrame:
    """Classic approach: per-horizon-bin empirical quantile of |error| (no ML, no SW).
    Returns a pred-like frame with mu=0, s=quantile, used with q=1."""
    out = pd.DataFrame(index=test.index)
    bt = np.digitize(train.horizon_days, bins)
    bs = np.digitize(test.horizon_days, bins)
    for c in COMPONENTS:
        qmap = {b: np.quantile(np.abs(train[f"err_{c}"].values[bt == b]),
                               1 - alpha / 3) for b in np.unique(bt)}
        fallback = max(qmap.values())
        out[f"mu_{c}"] = 0.0
        out[f"s_{c}"] = [qmap.get(b, fallback) for b in bs]
    return out
