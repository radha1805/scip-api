"""Layer 1 end-to-end: build pairs -> train error model -> calibrate -> evaluate.

Real data:      python scripts/run_layer1.py --sw data/SW-All.csv --tle data/tle_history.txt
Synthetic test: python scripts/run_layer1.py --synthetic

Time split (no shuffling, no leakage):
  train  : epoch <  2024-03-01
  calib  : 2024-03-01 .. 2024-04-30   (deliberately quiet-ish: static calibration
           sees few storms, which is the realistic operational situation)
  test   : epoch >= 2024-05-01        (contains May 2024, Oct 2024, Nov 2025 storms)
Pairs whose target_time crosses a split boundary are dropped (no label leakage).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scip_core.dataset import build_pairs  # noqa: E402
from scip_core.maneuvers import detect_maneuvers, drop_pairs_spanning_maneuvers  # noqa: E402
from scip_core.evaluate import empirical_baseline, report  # noqa: E402
from scip_core.model import (AdaptiveConformal, ErrorModel, MondrianConformal,  # noqa: E402
                             SplitConformal, scores)
from scip_core.spaceweather import SpaceWeather  # noqa: E402
from scip_core.tle import load_tles  # noqa: E402

TRAIN_END, CAL_END = pd.Timestamp("2024-03-01"), pd.Timestamp("2024-05-01")


def split(df):
    e, t = df.epoch, df.target_time
    tr = df[(t < TRAIN_END)]
    ca = df[(e >= TRAIN_END) & (t < CAL_END)]
    te = df[(e >= CAL_END)]
    return tr.reset_index(drop=True), ca.reset_index(drop=True), te.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sw")
    p.add_argument("--tle")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--n_sats", type=int, default=20)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", default="results")
    p.add_argument("--forecast", default="emulated",
                   help="'emulated' (testing only), 'none', or data/swpc_kp_forecast.csv (real)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.synthetic:
        from scip_core.synthetic import make_space_weather, make_tles
        os.makedirs("data", exist_ok=True)
        a.sw, a.tle = "data/synthetic_SW-All.csv", "data/synthetic_tles.txt"
        swdf = make_space_weather()
        swdf.to_csv(a.sw, index=False)
        with open(a.tle, "w") as f:
            f.write(make_tles(swdf, n_sats=a.n_sats))

    sw = SpaceWeather(a.sw)
    tles = load_tles(a.tle)
    print(f"TLEs: {len(tles)} across {tles.norad.nunique()} objects")
    df = build_pairs(tles, sw, with_oracle_window=True, forecast=a.forecast)
    man = detect_maneuvers(tles)
    man.to_csv(f"{a.out}/maneuvers.csv", index=False)
    n0 = len(df)
    df = drop_pairs_spanning_maneuvers(df, man)
    print(f"maneuvers detected: {len(man)}; pairs dropped: {n0 - len(df)}")
    if "fc_kp_max" in df:
        print(f"pairs with a Kp forecast: {df.fc_kp_max.notna().mean():.1%}")
    df.to_parquet(f"{a.out}/pairs.parquet") if _has_pq() else df.to_csv(f"{a.out}/pairs.csv")
    tr, ca, te = split(df)
    print(f"pairs: train {len(tr)}, calib {len(ca)}, test {len(te)}")

    reports = []
    # 1) classic empirical baseline (no ML, no space weather)
    pb = empirical_baseline(tr, te, a.alpha)
    reports.append(report(te, pb, np.ones(len(te)), "empirical-by-horizon"))

    for sw_on, tag in [(False, "ML no-SW"), (True, "ML +SW")]:
        m = ErrorModel(use_space_weather=sw_on).fit(tr)
        pc, pt = m.predict(ca), m.predict(te)
        sc_cal, sc_te = scores(ca, pc), scores(te, pt)
        reports.append(report(te, pt, SplitConformal(a.alpha).fit(sc_cal).quantiles(te),
                              f"{tag} + split conformal"))
        if sw_on:
            reports.append(report(te, pt, MondrianConformal(a.alpha).fit(sc_cal, ca).quantiles(te),
                                  f"{tag} + Mondrian(storm class)"))
            for g in (0.005, 0.02):
                q = AdaptiveConformal(a.alpha, gamma=g).fit(sc_cal).run(te, sc_te)
                reports.append(report(te, pt, q, f"{tag} + ACI(gamma={g})"))
            imp = pd.Series(m.mu["T"].feature_importances_, m.features).sort_values(ascending=False)
            imp.to_csv(f"{a.out}/feature_importance_T.csv")

    # 2) storm-aware: Kp-forecast feature + Mondrian calibration per FORECAST storm
    #    class, pooled from out-of-fold training scores + calibration scores (the
    #    calibration window alone rarely contains storms).
    if "fc_kp_max" in df:
        mf = ErrorModel(use_space_weather=True, use_forecast=True).fit(tr)
        pc, pt = mf.predict(ca), mf.predict(te)
        pool_df = pd.concat([tr, ca], ignore_index=True)
        pool_sc = np.concatenate([scores(tr, mf.oof_pred), scores(ca, pc)])
        sc_te = scores(te, pt)
        reports.append(report(te, pt, SplitConformal(a.alpha).fit(scores(ca, pc)).quantiles(te),
                              "ML +SW+Kp-forecast + split"))
        mon = MondrianConformal(a.alpha, group_col="fc_storm_class").fit(pool_sc, pool_df)
        q_mon = mon.quantiles(te)
        reports.append(report(te, pt, q_mon, "SCIP: +Kp-forecast + Mondrian(fc class, OOF pool)"))
        pd.Series(mon.q).to_csv(f"{a.out}/mondrian_quantiles.csv")
        out = te[["norad", "epoch", "target_time", "horizon_days", "fc_kp_max",
                  "window_kp_max", "err_R", "err_T", "err_N"]].copy()
        out = pd.concat([out, pt, pd.Series(q_mon, name="q", index=te.index)], axis=1)
        out.to_csv(f"{a.out}/test_predictions.csv", index=False)

    # oracle upper bound: knows realised space weather over the window
    mo = ErrorModel(use_space_weather=True, use_oracle=True).fit(tr)
    pc, pt = mo.predict(ca), mo.predict(te)
    reports.append(report(te, pt, SplitConformal(a.alpha).fit(scores(ca, pc)).quantiles(te),
                          "ORACLE window-SW + split (upper bound)"))

    res = pd.concat(reports, ignore_index=True)
    res.to_csv(f"{a.out}/layer1_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\nTarget coverage = {1 - a.alpha:.2f}\n")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def _has_pq():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
