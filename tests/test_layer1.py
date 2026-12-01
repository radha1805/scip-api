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
