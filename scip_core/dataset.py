"""Build (features, SGP4 error) pairs from TLE histories.

Pseudo-truth: the state from a LATER TLE evaluated at its own epoch (standard
TLE-consistency approach; Space-Track/CSpOC ephemerides are not public). For each
TLE i and each later TLE j within `max_horizon_days`:

    error = SGP4(TLE_i -> t_j) - SGP4(TLE_j -> t_j), expressed in the RTN frame of
    the pseudo-truth.

Features use only information available at epoch_i (no target leakage): mean
elements of TLE_i, TLE age/cadence history, horizon, causal space weather.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sgp4.api import Satrec

from .spaceweather import SpaceWeather, emulate_kp_forecast
from .tle import element_features


def rtn_matrix(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    R = r / np.linalg.norm(r)
    N = np.cross(r, v)
    N /= np.linalg.norm(N)
    T = np.cross(N, R)
    return np.vstack([R, T, N])


def _jd(sat):
    return sat.jdsatepoch, sat.jdsatepochF


def build_pairs(
    tles: pd.DataFrame,
    sw: SpaceWeather,
    max_horizon_days: float = 7.0,
    min_horizon_days: float = 0.1,
    max_pairs_per_tle: int = 8,
    with_oracle_window: bool = False,
    forecast: str = "emulated",  # 'emulated' | 'none' | path to SWPC forecast CSV
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for norad, g in tles.groupby("norad"):
        g = g.sort_values("epoch").reset_index(drop=True)
        sats = [Satrec.twoline2rv(a, b) for a, b in zip(g.line1, g.line2)]
        epochs = g.epoch.values
        truth_cache = {}
        for i, si in enumerate(sats):
            dt = (epochs - epochs[i]) / np.timedelta64(1, "D")
            cand = np.where((dt >= min_horizon_days) & (dt <= max_horizon_days))[0]
            if len(cand) == 0:
                continue
            if len(cand) > max_pairs_per_tle:
                cand = np.sort(rng.choice(cand, max_pairs_per_tle, replace=False))
            ef = element_features(si)
            prev_gap = -dt[i - 1] if i > 0 else np.nan
            bstar_chg = si.bstar - sats[i - 1].bstar if i > 0 else np.nan
            for j in cand:
                sj = sats[j]
                if j not in truth_cache:
                    e, rt, vt = sj.sgp4(*_jd(sj))
                    truth_cache[j] = (e, np.array(rt), np.array(vt))
                et, rt, vt = truth_cache[j]
                ep, rp, _ = si.sgp4(*_jd(sj))
                if et != 0 or ep != 0:
                    continue
                d = rtn_matrix(rt, vt) @ (np.array(rp) - rt)
                rows.append({
                    "norad": norad,
                    "epoch": epochs[i],
                    "target_time": epochs[j],
                    "horizon_days": dt[j],
                    "prev_gap_days": prev_gap,
                    "bstar_change": bstar_chg,
                    **ef,
                    "err_R": d[0], "err_T": d[1], "err_N": d[2],
                })
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No pairs built — check TLE cadence / horizons.")
    swf = sw.causal_features(df["epoch"]).set_index(df.index)
    df = pd.concat([df, swf], axis=1)
    df["storm_class"] = sw.storm_class(df["epoch"])
    # storm class over the propagation window: what actually happened (eval only)
    w = sw.window_features(df["epoch"], df["target_time"]).set_index(df.index)
    df["window_kp_max"] = w["win_kp_max"]
    if with_oracle_window:
        df = pd.concat([df, w[["win_ap_max", "win_ap_mean"]]], axis=1)
    if forecast == "emulated":
        df["fc_kp_max"] = emulate_kp_forecast(sw, df["epoch"], df["target_time"], seed=seed)
    elif forecast not in (None, "none"):
        from .spaceweather import load_swpc_forecasts, swpc_forecast_feature
        df["fc_kp_max"] = swpc_forecast_feature(load_swpc_forecasts(forecast),
                                                df["epoch"], df["target_time"])
    if "fc_kp_max" in df:
        df["fc_storm_class"] = np.digitize(df["fc_kp_max"].fillna(0), [5, 6, 7, 8, 9])
    df["err_pos"] = np.sqrt(df.err_R**2 + df.err_T**2 + df.err_N**2)
    return df.sort_values("epoch").reset_index(drop=True)
