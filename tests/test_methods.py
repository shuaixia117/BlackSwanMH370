"""方法实现测试：安慰剂排除、KP 标准误、功效判定、窗口越界、对齐规则与数值实现。
Method tests: placebo exclusion, KP standard error, power verdicts, window bounds,
alignment rules and numerical implementations.
"""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from mh370_study.contagion_tests import ContagionConfig, DccConfig, DccFdrEngine, ForbesRigobonEngine
from mh370_study.event_study import EventStudyConfig, EventStudyEngine
from mh370_study.garch_var import GarchVarConfig, GarchVarEngine
from mh370_study.power_mde import verdict
from mh370_study.stats_utils import bh_fdr, kp_inflation, placebo_centers


def _matrix_dcc_filter(z, a, b, qbar):
    """矩阵形式的 DCC 递推（参照实现）/ Matrix-form DCC recursion (reference implementation)."""
    q = qbar.copy()
    out = []
    for t in range(len(z)):
        outer = np.outer(z[t - 1], z[t - 1]) if t > 0 else qbar
        q = (1 - a - b) * qbar + a * outer + b * q
        r = q / np.sqrt(np.outer(np.diag(q), np.diag(q)))
        out.append(float(np.clip(r[0, 1], -0.999, 0.999)))
    return np.asarray(out)


def test_scalar_dcc_filter_matches_matrix_recursion():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(800, 2))
    z[:, 1] = 0.5 * z[:, 0] + 0.8 * z[:, 1]
    qbar = np.cov(z.T)
    np.testing.assert_array_equal(DccFdrEngine._dcc_filter(z, 0.04, 0.93, qbar), _matrix_dcc_filter(z, 0.04, 0.93, qbar))


def test_matrix_bootstrap_draws_equal_sequential_draws():
    r = np.random.default_rng(5).normal(size=181)
    g1, g2 = np.random.default_rng(1), np.random.default_rng(1)
    seq = np.array([g1.choice(r, size=36, replace=True).sum() for _ in range(500)])
    vec = g2.choice(r, size=(500, 36), replace=True).sum(axis=1)
    np.testing.assert_array_equal(seq, vec)


def test_bh_fdr_matches_statsmodels_with_ties():
    p = np.array([0.01, 0.01, 0.04, 0.2, np.nan, 0.04, 1.0])
    valid = ~np.isnan(p)
    np.testing.assert_allclose(bh_fdr(p)[valid], multipletests(p[valid], method="fdr_bh")[1])


def test_garch_cache_returns_identical_paths():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.standard_t(6, 500) * 0.01, index=pd.bdate_range("2010-01-01", periods=500))
    eng = GarchVarEngine(GarchVarConfig(distributions=("normal",), oos_burn_in=300, oos_refit_frequency=50))
    first = eng._rolling_oos_forecasts(x, (0.05, 0.01))
    again = eng._rolling_oos_forecasts(x, (0.05, 0.01))
    fresh = GarchVarEngine(eng.config)._rolling_oos_forecasts(x, (0.05, 0.01))
    np.testing.assert_array_equal(first[0][0.05], again[0][0.05])
    np.testing.assert_array_equal(first[0][0.01], fresh[0][0.01])


def test_placebo_windows_never_overlap_event_or_mh17():
    centers = placebo_centers(n=1200, event_center=550, lo=1, hi=120, valid_start=1, valid_stop=1080, base_block=(-40, 41), confounding_positions=(640,), confounding_block=5)
    assert len(centers) > 0
    assert not any((c + 1 <= 670) and (c + 120 >= 551) for c in centers)  # 真实事件窗 / true event window [551, 670]
    assert not any((c + 1 <= 645) and (c + 120 >= 635) for c in centers)  # MH17 ± 5


def test_long_window_placebo_pool_is_smaller_than_short_window_pool():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2012-01-02", periods=1200)
    z = pd.DataFrame(rng.normal(size=(1200, 2)), index=idx, columns=["A", "B"])
    out = DccFdrEngine(DccConfig(event_date=str(idx[550].date()), alignment_mode="contemporaneous", placebo_replications=5000)).run(z, [("A", "B")])
    draws = out.set_index("Window_Type")["Placebo_N_draws"]
    assert draws["long"] < draws["short"]
    fr = ForbesRigobonEngine(ContagionConfig(event_date=str(idx[550].date()), windows=(("w60", 60),), placebo_replications=5000)).run(z * 0.01, [("A", "B")])
    assert fr["Placebo_N_draws"].iloc[0] > 30


def test_kp_se_is_inflated_and_on_car_scale():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2012-01-02", periods=460)
    common = rng.normal(0, 0.004, len(idx))
    market = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx, name="MKT")
    assets = pd.DataFrame({f"A{i}": market.to_numpy() + common + rng.normal(0, 0.01, len(idx)) for i in range(12)}, index=idx)
    eng = EventStudyEngine(EventStudyConfig(event_date=str(idx[300].date()), bootstrap_replications=10, placebo_replications=10))
    row = eng.cross_sectional_inference(eng.run(assets, market), 181).set_index("Window_Type").loc["long"]
    assert row["Rbar_Estimation_Residual_Correlation"] > 0
    assert row["SE_CAR_KP"] > row["SE_CAR_plain"]
    assert np.isclose(row["SE_CAR_KP"] / row["SE_CAR_plain"], kp_inflation(int(row["N"]), row["Rbar_Estimation_Residual_Correlation"]))


def test_power_verdict_rules():
    assert verdict(-0.156, 0.033, 0.094, 0.10) == "SIGNIFICANT_EFFECT"
    assert verdict(0.01, 0.033, 0.094, 0.10) == "INFORMATIVE_NULL"
    assert verdict(0.01, 0.050, 0.140, 0.10) == "UNDERPOWERED"


def test_power_verdict_uses_primary_p_value_when_given():
    # |obs|/SE > 1.96，但主推断（如 FDR 后安慰剂 p）不显著 → 不得判为显著
    # |obs|/SE > 1.96 but the primary inference (e.g. FDR-adjusted placebo p) is not significant
    assert verdict(0.041, 0.019, 0.054, 0.10) == "SIGNIFICANT_EFFECT"
    assert verdict(0.041, 0.019, 0.054, 0.10, p_value=0.61) == "INFORMATIVE_NULL"
    assert verdict(0.001, 0.050, 0.140, 0.10, p_value=0.01) == "SIGNIFICANT_EFFECT"


def test_forbes_rigobon_interpretation_follows_fdr():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2010-01-04", periods=700)
    returns = pd.DataFrame(rng.normal(0, 0.01, size=(700, 4)), index=idx, columns=list("ABCD"))
    pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("C", "D")]
    out = ForbesRigobonEngine(ContagionConfig(event_date=str(idx[350].date()), placebo_replications=199)).run(returns, pairs)
    expected = np.where(out["FDR_Reject_contagion_5pct"], "contagion", "interdependence_or_none")
    assert (out["Interpretation"].to_numpy() == expected).all()
    assert out["Raw_p_below_5pct_uncorrected"].eq(out["Contagion_Placebo_p"] < 0.05).all()


def test_dcc_path_plots_requested_core_pair(tmp_path, monkeypatch):
    from mh370_study import figures

    rng = np.random.default_rng(12)
    idx = pd.bdate_range("2012-01-02", periods=400)
    residuals = pd.DataFrame(rng.normal(size=(400, 3)), index=idx, columns=["X", "C1", "C2"])
    seen = []
    original = figures.DataAligner.pair_align

    def spy(a, b, mode="contemporaneous", lag_first=True):
        seen.append((a.name, b.name))
        return original(a, b, mode=mode, lag_first=lag_first)

    monkeypatch.setattr(figures.DataAligner, "pair_align", staticmethod(spy))
    figures.dcc_path(residuals, tmp_path / "fig.png", str(idx[250].date()), pairs=[("MISSING", "C1"), ("C1", "C2")])
    assert seen == [("C1", "C2")]
    assert (tmp_path / "fig.png").exists()


def test_truncated_post_window_is_flagged():
    idx = pd.bdate_range("2012-01-02", periods=330)
    rng = np.random.default_rng(1)
    market = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx, name="MKT")
    asset = (market + rng.normal(0, 0.01, len(idx))).to_frame("A")
    out = EventStudyEngine(EventStudyConfig(event_date=str(idx[250].date()))).volatility_response(asset, market)
    assert out.loc[0, "Model_Status"].startswith("VOL_RESPONSE_FAILED")


def test_region_aware_dcc_uses_rule():
    rng = np.random.default_rng(6)
    idx = pd.bdate_range("2012-01-02", periods=400)
    z = pd.DataFrame(rng.normal(size=(400, 2)), index=idx, columns=["A", "B"])
    out = DccFdrEngine(DccConfig(event_date=str(idx[250].date()), placebo_replications=50)).run(z, [("A", "B")], alignment_for=lambda a, b: "contemporaneous")
    assert set(out["Alignment_Mode"]) == {"contemporaneous"}


def test_market_model_car_variance_matches_matrix_prediction_error():
    # 市场模型 SCAR 的方差应等于 σ²(L_W + ι'X_W(X'X)^{-1}X_W'ι)，与多因子模型同一公式
    # The market-model SCAR variance must equal σ²(L_W + ι'X_W(X'X)^{-1}X_W'ι), as in the factor models
    rng = np.random.default_rng(21)
    idx = pd.bdate_range("2012-01-02", periods=500)
    market = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx, name="MKT")
    asset = (0.0002 + 1.2 * market + rng.normal(0, 0.012, len(idx))).to_frame("A")
    ec = 300
    cfg = EventStudyConfig(event_date=str(idx[ec].date()), test_windows=(("post120", 1, 120),), placebo_replications=20, bootstrap_replications=20)
    row = EventStudyEngine(cfg).run(asset, market).iloc[0]
    est = slice(ec - 210, ec - 30 + 1)
    X = np.column_stack([np.ones(181), market.iloc[est].to_numpy()])
    y = asset["A"].iloc[est].to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    sigma2 = float(((y - X @ beta) ** 2).sum() / (181 - 2))
    Xw = np.column_stack([np.ones(120), market.iloc[ec + 1 : ec + 121].to_numpy()])
    s = Xw.sum(axis=0)
    var = sigma2 * (120 + float(s @ np.linalg.inv(X.T @ X) @ s))
    assert np.isclose(row["SCAR"], row["Actual_CAR"] / np.sqrt(var))


def test_windows_covering_mh17_are_flagged_reference_only():
    rng = np.random.default_rng(22)
    idx = pd.bdate_range("2012-01-02", periods=600)
    market = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx, name="MKT")
    assets = pd.DataFrame({f"A{i}": market + rng.normal(0, 0.01, len(idx)) for i in range(4)})
    ec = 300
    cfg = EventStudyConfig(event_date=str(idx[ec].date()), confounding_dates=(str(idx[ec + 88].date()),),
                           test_windows=(("post60", 1, 60), ("post120", 1, 120)), placebo_replications=20, bootstrap_replications=20)
    engine = EventStudyEngine(cfg)
    ev = engine.run(assets, market)
    cs = engine.cross_sectional_inference(ev, 181).set_index("Window_Type")
    assert cs.loc["post60", "Window_Status"] == "confirmatory"
    assert cs.loc["post120", "Window_Status"] == "spans_MH17_reference_only"
    vol = engine.volatility_response(assets, market)
    assert not vol["Post60_Covers_MH17"].any() and vol["Post120_Covers_MH17"].all()


def test_listing_market_region_and_factor_assignment_agree():
    from mh370_study.factor_models import assign_region
    from mh370_study.stats_utils import market_region_of, region_of

    # ADR 按交易日历归美洲；注册国家口径仍为亚洲 / ADRs follow the US calendar; domicile region stays Asia
    assert market_region_of("NASDAQ ADR", "China") == "Americas"
    assert region_of("China") == "Asia"
    factors = {("JKP:chn", "FF3"): None, ("JKP:chn", "FF5"): None}
    h_share = pd.Series({"ticker": "0753.HK", "exchange": "Hong Kong Stock Exchange", "country_or_region": "China"})
    a_share = pd.Series({"ticker": "600009.SS", "exchange": "Shanghai Stock Exchange", "country_or_region": "China"})
    adr = pd.Series({"ticker": "TCOM", "exchange": "NASDAQ ADR", "country_or_region": "China"})
    assert assign_region(h_share, factors).factor_region == "Asia Pacific"
    assert assign_region(a_share, factors).factor_region == "JKP:chn"
    assert assign_region(adr, factors).factor_region == "North America"


def test_patell_denominator_uses_model_degrees_of_freedom():
    ev = pd.DataFrame({"Ticker": list("ABCD"), "Window_Type": "w", "Actual_CAR": [0.01, 0.02, -0.01, 0.03],
                       "SCAR": [0.5, 1.0, -0.2, 1.5], "L_est": 181, "Model_Status": "OK"})
    engine = EventStudyEngine(EventStudyConfig(event_date="2014-03-10"))
    z2 = engine.cross_sectional_inference(ev, 181, n_params=2).iloc[0]["Patell_z"]
    z6 = engine.cross_sectional_inference(ev, 181, n_params=6).iloc[0]["Patell_z"]
    assert np.isclose(z2, 2.8 / np.sqrt(4 * 179 / 177))
    assert np.isclose(z6, 2.8 / np.sqrt(4 * 175 / 173))
