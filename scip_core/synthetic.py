"""Synthetic data for pipeline testing ONLY (never for paper results).

Writes a CelesTrak-format SW-All.csv and a TLE history where the "real" drag is
scaled by geomagnetic activity, while each published TLE carries the B* valid at its
own epoch — so SGP4 from an old TLE misses storm-driven decay, as in reality.
Storm dates mimic real events (Mar/Apr 2023, May 10-11 2024, Oct 10 2024, Nov 12 2025).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sgp4.api import WGS72, Satrec
from sgp4.exporter import export_tle

STORMS = [("2023-03-23", 160), ("2023-04-23", 210), ("2023-11-05", 120),
          ("2024-03-24", 110), ("2024-05-10", 400), ("2024-08-12", 150),
          ("2024-10-10", 300), ("2025-01-01", 130), ("2025-06-01", 180),
          ("2025-11-12", 330)]
KP_FROM_AP = [(0, 0), (3, 0.67), (7, 1.67), (15, 2.67), (27, 3.67), (48, 4.67),
              (80, 5.67), (140, 6.67), (240, 7.67), (400, 9)]


def _kp(ap):
    a, k = zip(*KP_FROM_AP)
    return np.interp(ap, a, k)


def _init(satnum, jd, bstar, el, brouwer_n=None):
    """sgp4init; if brouwer_n is given, solve for the Kozai mean motion that
    reproduces it (sgp4 outputs Brouwer 'nm', but sgp4init expects Kozai)."""
    nk = el["no_kozai"]
    for _ in range(4 if brouwer_n is not None else 1):
        s = Satrec()
        s.sgp4init(WGS72, "i", satnum, jd - 2433281.5, bstar, 0.0, 0.0, el["ecco"],
                   el["argpo"], el["inclo"], el["mo"], nk, el["nodeo"])
        if brouwer_n is None:
            break
        nk *= brouwer_n / s.no
    return s, nk


def make_space_weather(start="2023-01-01", end="2026-01-31", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    t3 = pd.date_range(start, periods=len(days) * 8, freq="3h")
    ap = np.exp(rng.normal(np.log(7), 0.6, len(t3)))
    for d, peak in STORMS:
        h = (t3 - pd.Timestamp(d)) / pd.Timedelta(hours=1)
        ap += peak * np.exp(-0.5 * ((h - 18) / 10) ** 2) * (h > 0)
    ap = np.clip(ap, 0, 400).round()
    f107 = 150 + 30 * np.sin(np.arange(len(days)) * 2 * np.pi / 27) + rng.normal(0, 8, len(days))
    rows = []
    for i, d in enumerate(days):
        a = ap[i * 8:(i + 1) * 8]
        k = np.round(_kp(a) * 10)
        r = {"DATE": d.strftime("%Y-%m-%d")}
        r.update({f"KP{j+1}": int(k[j]) for j in range(8)})
        r.update({f"AP{j+1}": int(a[j]) for j in range(8)})
        r["F10.7_OBS"] = round(f107[i], 1)
        r["F10.7_OBS_LAST81"] = round(f107[max(0, i - 80):i + 1].mean(), 1)
        r["F10.7_OBS_CENTER81"] = round(f107[max(0, i - 40):i + 41].mean(), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def make_tles(sw: pd.DataFrame, n_sats=20, start="2023-02-01", end="2025-12-31",
              seed=0) -> str:
    rng = np.random.default_rng(seed)
    ap_series = []
    for _, r in sw.iterrows():
        for j in range(8):
            ap_series.append((pd.Timestamp(r["DATE"]) + pd.Timedelta(hours=3 * j), r[f"AP{j+1}"]))
    ap_jd = np.array([a.to_julian_date() for a, _ in ap_series])
    ap_v = np.array([b for _, b in ap_series], float)

    def drag_factor(jd):
        ap = ap_v[max(0, np.searchsorted(ap_jd, jd) - 1)]
        return 1 + (ap / 30.0) ** 0.9

    t_end = pd.Timestamp(end).to_julian_date()
    lines = []
    for k in range(n_sats):
        alt = rng.uniform(380, 650)
        a = 6378.137 + alt
        n = np.sqrt(398600.4418 / a**3) * 60  # rad/min
        b0 = rng.uniform(1e-4, 6e-4) * (550 / alt) ** 3
        el = dict(ecco=rng.uniform(1e-4, 2e-3), argpo=rng.uniform(0, 6.28),
                  inclo=np.radians(rng.choice([43, 53, 70, 97.5])), mo=rng.uniform(0, 6.28),
                  no_kozai=n, nodeo=rng.uniform(0, 6.28))
        t = pd.Timestamp(start).to_julian_date() + rng.uniform(0, 0.5)
        while t < t_end and el["no_kozai"] * 1440 / (2 * np.pi) < 16.2:
            bstar_pub = b0 * drag_factor(t) * rng.lognormal(0, 0.1)  # what the TLE says
            s, _ = _init(90000 + k, t, bstar_pub, el, el.get("n_brouwer"))
            l1, l2 = export_tle(s)
            lines += [l1, l2]
            # true evolution to next epoch with time-varying drag (3h steps)
            gap = rng.uniform(0.3, 1.6)
            t_next = t + gap
            tt = t
            cur = el.copy()
            while tt < t_next:
                step = min(0.125, t_next - tt)
                nb = cur.get("n_brouwer")
                s2, _ = _init(1, tt, b0 * drag_factor(tt), cur, nb)
                e, _, _ = s2.sgp4_tsince(step * 1440.0)
                if e != 0:
                    break
                # zero-drag twin isolates the drag change in mean motion (sgp4's nm
                # is not directly re-usable as an input mean motion)
                z, _ = _init(1, tt, 0.0, cur, nb)
                z.sgp4_tsince(step * 1440.0)
                nb = s2.no * s2.nm / z.nm
                cur = dict(ecco=max(s2.em, 1e-6), argpo=s2.om % (2 * np.pi), inclo=s2.im,
                           mo=s2.mm % (2 * np.pi), no_kozai=cur["no_kozai"] * nb / s2.no,
                           nodeo=s2.Om % (2 * np.pi), n_brouwer=nb)
                tt += step
            else:
                # orbit-determination noise in the next published TLE (~100 m along-track)
                cur["mo"] = (cur["mo"] + rng.normal(0, 0.1 / a)) % (2 * np.pi)
                el, t = cur, t_next
                continue
            break
    return "\n".join(lines) + "\n"
