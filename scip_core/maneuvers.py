"""Maneuver detection for TLE histories.

A thrust maneuver makes the later TLE a bad "truth" for the earlier one, so pairs that
span a maneuver must be dropped. IMPORTANT: we only use signatures that atmospheric drag
CANNOT produce, so storm-driven errors (the thing we study) are never filtered out:

  1. Semi-major axis INCREASE between consecutive TLEs (drag only lowers the orbit)
  2. Inclination jump (drag doesn't change inclination measurably)

Thresholds are per-object robust: max(absolute floor, k * MAD of the object's own
consecutive changes), so TLE fitting noise isn't mistaken for a burn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sgp4.api import Satrec

MU = 398600.4418


def _a_km(s: Satrec) -> float:
    n = s.no_kozai / 60.0
    return (MU / n**2) ** (1 / 3)


def detect_maneuvers(tles: pd.DataFrame, da_floor_km=0.15, dinc_floor_deg=0.008,
                     k_mad=6.0) -> pd.DataFrame:
    """Returns one row per detected maneuver: norad, t_before, t_after, da_km, dinc_deg."""
    out = []
    for norad, g in tles.groupby("norad"):
        g = g.sort_values("epoch")
        sats = [Satrec.twoline2rv(a, b) for a, b in zip(g.line1, g.line2)]
        if len(sats) < 3:
            continue
        a = np.array([_a_km(s) for s in sats])
        inc = np.degrees([s.inclo for s in sats])
        da, dinc = np.diff(a), np.abs(np.diff(inc))
        mad_a = np.median(np.abs(da - np.median(da))) * 1.4826
        mad_i = np.median(np.abs(dinc - np.median(dinc))) * 1.4826
        thr_a = max(da_floor_km, np.median(da) + k_mad * mad_a)
        thr_i = max(dinc_floor_deg, np.median(dinc) + k_mad * mad_i)
        ep = g.epoch.values
        for i in np.where((da > thr_a) | (dinc > thr_i))[0]:
            out.append({"norad": norad, "t_before": ep[i], "t_after": ep[i + 1],
                        "da_km": da[i], "dinc_deg": dinc[i]})
    return pd.DataFrame(out, columns=["norad", "t_before", "t_after", "da_km", "dinc_deg"])


def drop_pairs_spanning_maneuvers(pairs: pd.DataFrame, man: pd.DataFrame) -> pd.DataFrame:
    """Drop pairs (epoch, target_time] that overlap any maneuver window of that object."""
    if man.empty:
        return pairs
    keep = np.ones(len(pairs), bool)
    for norad, m in man.groupby("norad"):
        idx = np.where(pairs.norad.values == norad)[0]
        e = pairs.epoch.values[idx]
        t = pairs.target_time.values[idx]
        bad = np.zeros(len(idx), bool)
        for tb, ta in zip(m.t_before.values, m.t_after.values):
            bad |= (e < ta) & (t > tb)
        keep[idx[bad]] = False
    return pairs[keep].reset_index(drop=True)
