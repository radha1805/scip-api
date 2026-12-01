"""Space-weather loading and strictly-causal feature extraction.

Input format: CelesTrak SW-All.csv (https://celestrak.org/SpaceData/SW-All.csv).
Columns used: DATE, AP1..AP8 (3-hourly ap), KP1..KP8 (Kp x10), F10.7_OBS,
F10.7_OBS_LAST81.

Leakage rules (audit item: target leakage in the old code):
  * F10.7_OBS_CENTER81 is a *centred* 81-day mean -> uses 40 future days. Never used.
  * Daily F10.7 is measured at ~20 UT, so at time t we use the previous day's value.
  * 3-hourly ap/Kp for a bin is only known once the bin has closed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AP_COLS = [f"AP{i}" for i in range(1, 9)]
KP_COLS = [f"KP{i}" for i in range(1, 9)]
THREE_H = pd.Timedelta(hours=3)


class SpaceWeather:
    def __init__(self, sw_csv_path: str):
        raw = pd.read_csv(sw_csv_path)
        raw["DATE"] = pd.to_datetime(raw["DATE"])
        raw = raw.sort_values("DATE").reset_index(drop=True)

        # 3-hourly series; timestamp = END of the bin (when the value becomes known)
        rows = []
        for _, r in raw.iterrows():
            for k in range(8):
                ap, kp = r[AP_COLS[k]], r[KP_COLS[k]]
                if pd.isna(ap):
                    continue
                rows.append((r["DATE"] + (k + 1) * THREE_H, float(ap), float(kp) / 10.0))
        s = pd.DataFrame(rows, columns=["t_known", "ap", "kp"]).set_index("t_known")
        self.ap3h = s["ap"].astype(float)
        self.kp3h = s["kp"].astype(float)

        daily = raw.set_index("DATE")
        # value known from the start of the NEXT day
        self.f107 = daily["F10.7_OBS"].astype(float).shift(1, freq="D")
        self.f107_81 = daily["F10.7_OBS_LAST81"].astype(float).shift(1, freq="D")

        self._ap_t = self.ap3h.index.values.astype("datetime64[ns]").astype(np.int64)
        self._ap = self.ap3h.values
        self._kp = self.kp3h.values
        self._f_t = self.f107.index.values.astype("datetime64[ns]").astype(np.int64)
        self._f = self.f107.values
        self._f81 = self.f107_81.reindex(self.f107.index).values

    # ------------------------------------------------------------------ #
    def _window(self, t_ns: np.ndarray, hours: float):
        """Index range [lo, hi) of 3h bins known in (t-hours, t]."""
        hi = np.searchsorted(self._ap_t, t_ns, side="right")
        lo = np.searchsorted(self._ap_t, t_ns - int(hours * 3600e9), side="right")
        return lo, hi

    def _agg(self, arr, lo, hi, fn):
        out = np.full(len(lo), np.nan)
        for i, (a, b) in enumerate(zip(lo, hi)):
            if b > a:
                out[i] = fn(arr[a:b])
        return out

    def causal_features(self, times: pd.DatetimeIndex | np.ndarray) -> pd.DataFrame:
        """Features using only data known at each time t."""
        t_ns = pd.to_datetime(times).values.astype("datetime64[ns]").astype(np.int64)
        lo3, hi = self._window(t_ns, 3)
        lo24, _ = self._window(t_ns, 24)
        lo72, _ = self._window(t_ns, 72)
        fi = np.searchsorted(self._f_t, t_ns, side="right") - 1
        fi = np.clip(fi, 0, len(self._f) - 1)
        return pd.DataFrame(
            {
                "ap_now": self._agg(self._ap, lo3, hi, np.max),
                "ap_max_24h": self._agg(self._ap, lo24, hi, np.max),
                "ap_mean_72h": self._agg(self._ap, lo72, hi, np.mean),
                "kp_max_24h": self._agg(self._kp, lo24, hi, np.max),
                "f107": self._f[fi],
                "f107_81": self._f81[fi],
            }
        )

    def window_features(self, t0, t1) -> pd.DataFrame:
        """ORACLE features over the propagation window (t0, t1].

        Uses future data -> only for upper-bound analysis or when an ap forecast is
        substituted. Never mix into the default model.
        """
        a = pd.to_datetime(t0).values.astype("datetime64[ns]").astype(np.int64)
        b = pd.to_datetime(t1).values.astype("datetime64[ns]").astype(np.int64)
        lo = np.searchsorted(self._ap_t, a, side="right")
        hi = np.searchsorted(self._ap_t, b, side="right")
        return pd.DataFrame(
            {
                "win_ap_max": self._agg(self._ap, lo, hi, np.max),
                "win_ap_mean": self._agg(self._ap, lo, hi, np.mean),
                "win_kp_max": self._agg(self._kp, lo, hi, np.max),
            }
        )

    def storm_class(self, times) -> np.ndarray:
        """NOAA G-scale from max Kp in the last 24h: 0=quiet/G0 ... 5=G5."""
        kp = self.causal_features(times)["kp_max_24h"].values
        return np.digitize(kp, [5, 6, 7, 8, 9], right=False)


def emulate_kp_forecast(sw: SpaceWeather, epochs, targets, sigma=0.8, miss_rate=0.2,
                        max_lead_days=3.0, seed=0) -> np.ndarray:
    """EMULATED 3-day Kp forecast (max Kp over [epoch, min(target, epoch+3d)]).

    Realised max Kp + Gaussian error; with prob. `miss_rate` the forecaster misses
    the disturbance and just persists the last-24h Kp. Clearly labelled as an
    emulation — replace with archived NOAA SWPC 3-day forecasts for paper results
    (load_swpc_forecasts), which is the honest operational input.
    """
    rng = np.random.default_rng(seed)
    e = pd.to_datetime(epochs)
    t = pd.to_datetime(targets)
    lead_end = np.minimum(t.values, (e + pd.Timedelta(days=max_lead_days)).values)
    real = sw.window_features(e, pd.DatetimeIndex(lead_end))["win_kp_max"].values
    persist = sw.causal_features(e)["kp_max_24h"].values
    fc = np.clip(real + rng.normal(0, sigma, len(real)), 0, 9)
    miss = rng.random(len(real)) < miss_rate
    fc[miss] = persist[miss]
    return fc


def load_swpc_forecasts(path: str) -> pd.DataFrame:
    """Archived SWPC 3-day forecasts as CSV: issue_time, valid_start, valid_end, kp.
    (Parse NOAA's 3-day-forecast text products into this table first.)"""
    df = pd.read_csv(path, parse_dates=["issue_time", "valid_start", "valid_end"])
    return df.sort_values("issue_time")


def swpc_forecast_feature(fc: pd.DataFrame, epochs, targets) -> np.ndarray:
    """Max forecast Kp over the window, using only forecasts issued before epoch."""
    out = np.full(len(epochs), np.nan)
    for i, (e, t) in enumerate(zip(pd.to_datetime(epochs), pd.to_datetime(targets))):
        latest = fc[fc.issue_time <= e]
        if latest.empty:
            continue
        latest = latest[latest.issue_time == latest.issue_time.max()]
        win = latest[(latest.valid_end > e) & (latest.valid_start < t)]
        if not win.empty:
            out[i] = win.kp.max()
    return out
