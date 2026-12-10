"""G-04 trend stratejileri (K-28 ön kaydı): sinyal doğruluğu, lookahead yok, bant, funding filtresi."""

import numpy as np
import pandas as pd
import pytest

from kripto_lab.strategies import trend

DAY = pd.Timedelta(days=1)


def _hourly(daily_close, start="2021-01-01"):
    """Günlük kapanışları verilen saatlik barlar (gün içi sabit)."""
    daily_close = np.asarray(daily_close, float)
    n = len(daily_close) * 24
    idx = pd.date_range(start, periods=n, freq="1h", tz="UTC", name="open_time")
    close = np.repeat(daily_close, 24)
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
        },
        index=idx,
    )


def _rw(n_days=400, seed=0, drift=0.0, vol=0.03):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(drift, vol, n_days)))


# --- günlük çubuklar ----------------------------------------------------------------------------


def test_daily_bars_use_last_hour_close_and_skip_partial_days():
    bars = _hourly(np.arange(1, 11, dtype=float))
    bars = bars[bars.index >= bars.index[0] + pd.Timedelta(hours=3)]  # ilk gün eksik
    bars = bars[bars.index < bars.index[-1] - pd.Timedelta(hours=4)]  # son gün eksik
    d = trend.daily_bars(bars)
    assert d.index[0] == pd.Timestamp("2021-01-02", tz="UTC")
    assert d.index[-1] == pd.Timestamp("2021-01-09", tz="UTC")
    assert d["close"].iloc[0] == 2.0


# --- sinyaller ----------------------------------------------------------------------------------


def test_tsmom_sign_of_l_day_return():
    close = pd.Series([10, 11, 12, 11, 9, 9, 10.0])
    s = trend.tsmom_signal(close, lookback=2, long_only=False)
    # d=2: 12/10 > 1 -> +1; d=3: 11/11 -> 0; d=4: 9/12 -> -1; d=5: 9/11 -> -1; d=6: 10/9 -> +1
    np.testing.assert_array_equal(s.to_numpy()[2:], [1, 0, -1, -1, 1])
    assert s.iloc[:2].isna().all()
    lf = trend.tsmom_signal(close, lookback=2, long_only=True)
    np.testing.assert_array_equal(lf.to_numpy()[2:], [1, 0, 0, 0, 1])


def test_ensemble_is_mean_of_signs():
    close = pd.Series(np.r_[np.linspace(100, 200, 170), np.linspace(200, 150, 30)])
    s = trend.ensemble_signal(close, lookbacks=(20, 40, 80, 160), long_only=False)
    exp = np.mean([np.sign(close / close.shift(lb) - 1) for lb in (20, 40, 80, 160)], axis=0)
    np.testing.assert_allclose(s.to_numpy()[160:], exp[160:])
    assert s.iloc[:160].isna().all()
    assert set(np.round(s.dropna().unique(), 2)) <= {-1, -0.5, 0, 0.5, 1}
    lf = trend.ensemble_signal(close, lookbacks=(20, 40, 80, 160), long_only=True)
    np.testing.assert_allclose(lf.dropna().to_numpy(), np.maximum(s.dropna().to_numpy(), 0))


def test_donchian_state_machine_long_short():
    # N=4, çıkış penceresi 2. Kapanış = yüksek = düşük (basit).
    c = [10, 10, 10, 10, 11, 12, 12, 11, 10.5, 9, 8, 7, 7.5, 8, 9]
    d = pd.DataFrame({"close": c, "high": c, "low": c})
    s = trend.donchian_signal(d, n=4, long_only=False)
    # gün 4: 11 > max(gün 0..3)=10 -> long; gün 7: 11 < min(gün 5,6)=12 -> çık;
    # gün 8: 10.5 < min(gün 4..7)=11 -> short; gün 13: 8 > max(gün 11,12)=7.5 -> short'tan çık;
    # gün 14: 9 > max(gün 10..13)=8 -> yeniden long
    exp = [np.nan] * 4 + [1, 1, 1, 0, -1, -1, -1, -1, -1, 0, 1]
    np.testing.assert_array_equal(s.to_numpy(), exp)
    lf = trend.donchian_signal(d, n=4, long_only=True)
    np.testing.assert_array_equal(lf.to_numpy()[4:], np.maximum(np.array(exp[4:]), 0))


def test_donchian_uses_previous_days_only():
    c = [10, 10, 10, 10, 10.0]
    d = pd.DataFrame({"close": c, "high": [10, 10, 10, 10, 50.0], "low": c})
    # gün 4'ün kendi yükseği (50) kırılım seviyesine dahil edilmez
    assert trend.donchian_signal(d, n=4, long_only=False).iloc[4] == 0


def test_realized_vol_30d_annualized():
    rng = np.random.default_rng(1)
    close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 60)))
    vol = trend.realized_vol(close, window=30)
    r = close.pct_change()
    assert vol.iloc[30] == pytest.approx(r.iloc[1:31].std(ddof=1) * np.sqrt(365.25))
    assert vol.iloc[:30].isna().all()


def test_vol_target_scales_and_caps():
    sig = pd.Series([1.0, 1.0, -1.0, 0.5, np.nan])
    vol = pd.Series([0.8, 0.1, 0.4, 0.4, 0.4])
    e = trend.vol_target(sig, vol, target_vol=0.40, cap=3.0)
    np.testing.assert_allclose(e.to_numpy()[:4], [0.5, 3.0, -1.0, 0.5])
    assert np.isnan(e.iloc[4])


# --- bant kuralı (K-28 / K-14) -------------------------------------------------------------------


def test_band_trades_only_on_direction_change_or_over_25pct():
    target = pd.Series([1.0, 1.2, 1.3, 0.9, -0.5, -0.55, 0.0, 0.0, 0.3, np.nan, 0.31])
    out = trend.apply_band(target, band=0.25)
    # 1.2: %20 -> kal 1.0; 1.3: %30 -> 1.3; 0.9: |0.4|/1.3=%30.8 -> 0.9; -0.5 yön -> al;
    # -0.55: %10 -> kal; 0 yön -> 0; 0 -> 0; 0.3 yön -> 0.3; NaN -> flat (yön değişimi);
    # 0.31 yön -> 0.31
    np.testing.assert_allclose(
        out.to_numpy(), [1.0, 1.0, 1.3, 0.9, -0.5, -0.5, 0.0, 0.0, 0.3, 0.0, 0.31]
    )


def test_band_exactly_25pct_does_not_trade():
    out = trend.apply_band(pd.Series([1.0, 1.25, 0.75]), band=0.25)
    np.testing.assert_allclose(out.to_numpy(), [1.0, 1.0, 1.0])


# --- funding filtresi ----------------------------------------------------------------------------


def _funding(days, rate_by_day, start="2021-01-01"):
    idx = pd.date_range(start, periods=days * 3, freq="8h", tz="UTC", name="funding_time")
    rates = np.repeat(np.asarray(rate_by_day, float), 3)
    return pd.DataFrame({"funding_rate": rates}, index=idx)


def test_funding_annualized_7d_uses_only_stamps_before_decision():
    days = pd.date_range("2021-01-01", periods=10, freq="1D", tz="UTC")
    rates = [0.0001] * 9 + [0.01]  # son günün damgaları çok yüksek
    f = _funding(10, rates)
    ann = trend.funding_annualized_7d(f, days)
    # gün 7 (8. gün) sonu karar: [gün1, gün8) = 21 damga × 0.0001 -> 0.0021 × 365.25/7
    assert ann.iloc[7] == pytest.approx(21 * 0.0001 * 365.25 / 7)
    # gün 8 kararı gün 9'un damgalarını görmez
    assert ann.iloc[8] == pytest.approx(21 * 0.0001 * 365.25 / 7)
    assert ann.iloc[9] > 0.5
    assert ann.iloc[:6].isna().all()  # 7 günlük pencere dolmadan karar yok -> NaN


def test_funding_filter_halves_long_only_above_threshold():
    exposure = pd.Series([2.0, 2.0, -2.0, 1.0, 1.0])
    ann = pd.Series([0.31, 0.29, 0.90, 0.0, 0.30])
    out = trend.funding_filter(exposure, ann, threshold=0.30)
    # 0.31 > %30 -> yarı; 0.29 -> aynı; short -> filtre yok; 0 -> yok; tam %30 -> yok
    # (long + NaN funding artık HATA: D-18, bkz. test_fixes_d17_d24)
    np.testing.assert_allclose(out.to_numpy(), [1.0, 2.0, -2.0, 1.0, 1.0])


# --- uçtan uca saatlik pozisyon -----------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        trend.Spec("A", True, 30),
        trend.Spec("A", False, 180),
        trend.Spec("B", False, 20),
        trend.Spec("B", True, 55),
        trend.Spec("C", False),
        trend.Spec("D", False),
        trend.Spec("D", True),
        trend.Spec("BH"),
    ],
)
def test_positions_no_lookahead(spec):
    """Gelecek fiyatlar/funding değiştirilince geçmiş pozisyonlar değişmez."""
    bars = _hourly(_rw(400, seed=2, drift=0.002))
    fund = _funding(400, np.full(400, 0.0005))
    base = trend.positions(bars, spec, funding=fund)
    cut = bars.index[24 * 300 + 23]
    bars2 = bars.copy()
    bars2.loc[bars2.index > cut, ["open", "high", "low", "close"]] *= 0.3
    fund2 = fund.copy()
    fund2.loc[fund2.index > cut, "funding_rate"] = 0.05
    alt = trend.positions(bars2, spec, funding=fund2)
    pd.testing.assert_series_equal(base[base.index <= cut], alt[alt.index <= cut])


def test_positions_change_only_at_daily_close_and_respect_cap():
    bars = _hourly(_rw(400, seed=3, drift=0.001, vol=0.01))
    pos = trend.positions(bars, trend.Spec("C", False), funding=None)
    changes = pos.index[pos.diff().fillna(0) != 0]
    assert len(changes) > 0 and all(t.hour == 23 for t in changes)
    assert pos.abs().max() <= 1.0 + 1e-12  # pozisyon = maruziyet / 3
    assert (pos.abs() * trend.LEVERAGE).max() <= 3.0 + 1e-9


def test_positions_flat_during_warmup():
    bars = _hourly(_rw(300, seed=4, drift=0.003))
    pos = trend.positions(bars, trend.Spec("A", False, 180), funding=None)
    # 180 günlük getiri gün 180'in kapanışında ilk kez var -> ondan önce flat
    assert (pos[pos.index < bars.index[0] + 180 * DAY + pd.Timedelta(hours=23)] == 0).all()


def test_positions_exposure_matches_manual_pipeline():
    bars = _hourly(_rw(300, seed=5, drift=0.002))
    pos = trend.positions(bars, trend.Spec("A", False, 60), funding=None)
    d = trend.daily_bars(bars)
    sig = trend.tsmom_signal(d["close"], 60, long_only=False)
    exp = trend.apply_band(trend.vol_target(sig, trend.realized_vol(d["close"])))
    at_close = pos[pos.index.hour == 23] * trend.LEVERAGE
    np.testing.assert_allclose(at_close.to_numpy(), exp.to_numpy())


def test_funding_filter_family_requires_funding():
    bars = _hourly(_rw(200))
    with pytest.raises(ValueError, match="funding"):
        trend.positions(bars, trend.Spec("D", False), funding=None)


def test_spec_validation_and_names():
    assert trend.Spec("A", True, 30).name == "A_LF_30"
    assert trend.Spec("C", False).name == "C_LS"
    assert trend.Spec("BH").name == "VT_BH"
    with pytest.raises(ValueError):
        trend.Spec("A", False, 45)  # ön kayıtta olmayan parametre
    with pytest.raises(ValueError):
        trend.Spec("C", False, 20)


def test_preregistered_grid_has_18_trials_per_symbol():
    specs = trend.preregistered_specs()
    assert len(specs) == 18
    assert len({s.name for s in specs}) == 18


def test_portfolio_equity_sums_half_capital_sleeves():
    idx = pd.date_range("2022-01-01", periods=4, freq="1h", tz="UTC")
    a = pd.Series([0.5, 0.6, 0.55, 0.7], index=idx)
    b = pd.Series([0.5, 0.45, 0.5, 0.4], index=idx)
    eq = trend.portfolio_equity([a, b])
    np.testing.assert_allclose(eq.to_numpy(), [1.0, 1.05, 1.05, 1.1])
    with pytest.raises(ValueError):
        trend.portfolio_equity([a, b.iloc[:3]])


# --- inceleme regresyonları (HIGH) ---------------------------------------------------------------


def test_interior_incomplete_day_raises_not_silently_dropped():
    """Seri ortasında eksik gün atlanırsa shift(L)/rolling(30) takvim günü değil satır sayar."""
    bars = _hourly(_rw(60, seed=8))
    holed = bars.drop(index=bars.index[24 * 30 + 5])  # gün 30'dan bir saat eksik
    with pytest.raises(ValueError, match="eksik"):
        trend.daily_bars(holed)


def test_zero_vol_goes_flat_not_max_leverage():
    sig = pd.Series([1.0, -1.0, 1.0])
    vol = pd.Series([0.0, 0.0, 0.4])
    e = trend.vol_target(sig, vol)
    assert np.isnan(e.iloc[0]) and np.isnan(e.iloc[1])
    assert e.iloc[2] == pytest.approx(1.0)
