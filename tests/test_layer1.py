import numpy as np
import pandas as pd
import pytest

from scip_core.dataset import build_pairs, rtn_matrix
from scip_core.model import AdaptiveConformal, SplitConformal, conformal_q
from scip_core.spaceweather import SpaceWeather
from scip_core.synthetic import make_space_weather, make_tles
from scip_core.tle import load_tles


@pytest.fixture(scope="module")
def sw(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "sw.csv"
    make_space_weather(start="2024-04-01", end="2024-06-30").to_csv(p, index=False)
    return SpaceWeather(str(p))


def test_causal_features_ignore_future(sw):
    """Changing space weather AFTER t must not change features at t."""
    t = pd.DatetimeIndex(["2024-05-09 12:00"])
    before = sw.causal_features(t)
    orig = sw._ap
    sw._ap = orig.copy()
    future = sw._ap_t > t.values.astype("datetime64[ns]").astype(np.int64)[0]
    sw._ap[future] = 999
    try:
        pd.testing.assert_frame_equal(before, sw.causal_features(t))
    finally:
        sw._ap = orig


def test_storm_visible_only_after_onset(sw):
    pre = sw.causal_features(pd.DatetimeIndex(["2024-05-10 00:00"]))["ap_max_24h"][0]
    post = sw.causal_features(pd.DatetimeIndex(["2024-05-11 12:00"]))["ap_max_24h"][0]
    assert post > 5 * pre


def test_f107_is_previous_day(sw):
    f = sw.causal_features(pd.DatetimeIndex(["2024-05-10 23:00"]))["f107"][0]
    assert f == sw.f107.loc["2024-05-10"]  # = observed value of 2024-05-09


def test_rtn_orthonormal():
    M = rtn_matrix(np.array([7000.0, 10, 5]), np.array([0.1, 7.5, 0.3]))
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-12)


def test_pairs_zero_error_at_same_tle(sw, tmp_path):
    p = tmp_path / "t.txt"
    p.write_text(make_tles(make_space_weather(start="2024-04-01", end="2024-06-30"),
                           n_sats=2, start="2024-04-02", end="2024-04-20"))
    df = build_pairs(load_tles(str(p)), sw, forecast="none")
    assert (df.target_time > df.epoch).all()
    assert df.err_pos.median() < 50  # quiet, short horizons: km-level


def test_split_conformal_coverage_iid():
    rng = np.random.default_rng(1)
    cov = []
    for _ in range(200):
        s = np.abs(rng.normal(size=501))
        q = conformal_q(s[:500], 0.1)
        cov.append(s[500] <= q)
    assert 0.85 < np.mean(cov) <= 0.97


def test_aci_delayed_feedback_no_peek():
    """Quantile used at row i must not depend on rows revealed after epoch_i."""
    n = 300
    t0 = pd.Timestamp("2024-01-01")
    df = pd.DataFrame({"epoch": [t0 + pd.Timedelta(hours=i) for i in range(n)]})
    df["target_time"] = df.epoch + pd.Timedelta(days=2)
    s = np.abs(np.random.default_rng(0).normal(size=n))
    q1 = AdaptiveConformal(0.1).fit(np.abs(np.random.default_rng(2).normal(size=500))).run(df, s)
    s2 = s.copy()
    s2[-10:] = 100.0  # last rows' labels arrive after everyone's epoch
    q2 = AdaptiveConformal(0.1).fit(np.abs(np.random.default_rng(2).normal(size=500))).run(df, s2)
    assert np.allclose(q1, q2)


SAMPLE_3DAY = """:Product: 3-Day Forecast
:Issued: 2024 May 10 1230 UTC
# Prepared by the U.S. Dept. of Commerce, NOAA, Space Weather Prediction Center
A. NOAA Geomagnetic Activity Observation and Forecast

NOAA Kp index breakdown May 10-May 12 2024

             May 10       May 11       May 12
00-03UT       2.67         8.00 (G4)    5.00 (G1)
03-06UT       2.33         8.67 (G4)    4.33
06-09UT       2.00         7.67 (G3)    4.00
09-12UT       2.00         7.00 (G3)    3.67
12-15UT       3.00         6.67 (G3)    3.33
15-18UT       6.00 (G2)    6.00 (G2)    3.00
18-21UT       8.33 (G4)    5.67 (G2)    3.00
21-00UT       8.67 (G4)    5.33 (G1)    3.00
"""


def test_swpc_parser():
    from scip_core.swpc import parse_three_day_forecast
    df = parse_three_day_forecast(SAMPLE_3DAY)
    assert len(df) == 24
    assert (df.issue_time == pd.Timestamp("2024-05-10 12:30")).all()
    r = df[df.valid_start == pd.Timestamp("2024-05-11 03:00")]
    assert r.kp.iloc[0] == 8.67


def test_maneuver_filter_keeps_drag_only_orbits(tmp_path):
    from scip_core.maneuvers import detect_maneuvers
    sw = make_space_weather(start="2024-04-01", end="2024-06-30")
    p = tmp_path / "t.txt"
    p.write_text(make_tles(sw, n_sats=3, start="2024-04-02", end="2024-06-20"))
    assert len(detect_maneuvers(load_tles(str(p)))) == 0  # storms != maneuvers


def test_maneuver_filter_catches_orbit_raise(tmp_path):
    from sgp4.api import WGS72, Satrec
    from sgp4.exporter import export_tle
    from scip_core.maneuvers import detect_maneuvers
    lines = []
    for k in range(12):
        n = 0.0656 * (0.999 if k >= 6 else 1.0) * (1 + 1e-6 * k)  # raise at k=6
        s = Satrec()
        s.sgp4init(WGS72, "i", 5, 24000 + k, 1e-4, 0, 0, 1e-3, 1, 0.9, 0.5, n, 2)
        lines += list(export_tle(s))
    p = tmp_path / "m.txt"
    p.write_text("\n".join(lines))
    man = detect_maneuvers(load_tles(str(p)))
    assert len(man) == 1 and man.da_km.iloc[0] > 1
