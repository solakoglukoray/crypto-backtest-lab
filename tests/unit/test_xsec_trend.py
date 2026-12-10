"""G-14 çapraz-kesit trend portföyü (K-36): ağırlık normalizasyonu, vol hedefi, tavan, bant,
evren çıkışı, funding filtresi, lookahead yok."""

import numpy as np
import pandas as pd
import pytest

from kripto_lab.strategies import xsec_trend as xs

DAYS = pd.date_range("2021-01-01", periods=400, freq="1D", tz="UTC")


def _closes(n_sym=4, seed=0, drift=0.002, n_days=400):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.03, (n_days, n_sym))
    idx = pd.date_range("2021-01-01", periods=n_days, freq="1D", tz="UTC")
    return pd.DataFrame(
        100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=[f"S{i}USDT" for i in range(n_sym)]
    )


# --- ağırlık normalizasyonu (kural: koşudan önce) ----------------------------------------------


def test_raw_weights_inverse_vol_normalized_over_whole_universe():
    signal = pd.Series({"A": 1.0, "B": -1.0, "C": 0.0, "D": 0.5})
    vol = pd.Series({"A": 0.5, "B": 1.0, "C": 0.25, "D": 1.0})
    w = xs.raw_weights(signal, vol)
    inv = 1 / vol
    expected = signal * inv / inv.sum()  # C sinyali 0 ama normalizasyona DAHİL
    pd.testing.assert_series_equal(w, expected, check_names=False)
    assert (inv / inv.sum()).sum() == pytest.approx(1.0)


def test_raw_weights_exclude_undefined_vol_from_normalization():
    signal = pd.Series({"A": 1.0, "B": 1.0, "C": 1.0})
    vol = pd.Series({"A": 0.5, "B": np.nan, "C": 0.0})
    w = xs.raw_weights(signal, vol)
    assert w["A"] == pytest.approx(1.0)
    assert w["B"] == 0.0 and w["C"] == 0.0


def test_scale_to_target_hits_30pct_portfolio_vol():
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(rng.normal(0, 0.02, (30, 3)), columns=list("ABC"))
    p = pd.Series({"A": 0.2, "B": -0.3, "C": 0.5})
    e = xs.scale_to_target(p, rets, target_vol=0.30, cap=100.0)
    cov = rets.cov() * 365.25
    assert np.sqrt(e @ cov @ e) == pytest.approx(0.30)
    assert np.sign(e).equals(np.sign(p))


def test_scale_to_target_respects_gross_cap():
    rets = pd.DataFrame(np.random.default_rng(2).normal(0, 0.0005, (30, 2)), columns=list("AB"))
    p = pd.Series({"A": 0.5, "B": 0.5})
    e = xs.scale_to_target(p, rets, target_vol=0.30, cap=2.0)
    assert e.abs().sum() == pytest.approx(2.0)


def test_scale_to_target_zero_weights_or_zero_vol_is_flat():
    rets = pd.DataFrame(np.zeros((30, 2)), columns=list("AB"))
    assert (xs.scale_to_target(pd.Series({"A": 1.0, "B": 0.0}), rets) == 0).all()


# --- günlük hedefler: bant, aylık yeniden dengeleme, evren çıkışı ------------------------------


def _members(closes, keep=None):
    m = pd.DataFrame(True, index=closes.index, columns=closes.columns)
    if keep is not None:
        m.loc[:, :] = keep
    return m


def test_daily_targets_long_only_never_short_and_capped():
    closes = _closes(seed=3, drift=-0.003)
    e = xs.daily_targets(closes, _members(closes), xs.TRIALS["U-LF"])
    assert (e >= 0).all().all()
    assert (e.abs().sum(axis=1) <= 2.0 + 1e-9).all()


def test_symbol_leaving_universe_is_zero_from_month_start():
    closes = _closes(seed=4, drift=0.004)
    mem = _members(closes)
    # karar günü d -> d+1'de geçerli evren: S0, 2021-09-01'den itibaren evrende değil
    mem.loc[pd.Timestamp("2021-08-31", tz="UTC") :, "S0USDT"] = False
    e = xs.daily_targets(closes, mem, xs.TRIALS["U-LS"])
    assert e.loc["2021-08-30", "S0USDT"] != 0.0
    assert (e.loc["2021-08-31":, "S0USDT"] == 0.0).all()


def test_band_holds_between_month_starts_and_rebalances_on_month_start():
    closes = _closes(seed=5, drift=0.003)
    trial = xs.TRIALS["U-LS"]
    banded = xs.daily_targets(closes, _members(closes), trial)
    raw = xs.daily_targets(closes, _members(closes), trial, band=None)
    month_end = banded.index[(banded.index + pd.Timedelta(days=1)).day == 1]
    valid = raw.abs().sum(axis=1) > 0
    # ay sonu kararı (ay başı uygulanır) -> bant yok, hedefe birebir
    rows = month_end[valid.loc[month_end].to_numpy()]
    pd.testing.assert_frame_equal(banded.loc[rows], raw.loc[rows])
    # arada: bant yüzünden hedefler daha seyrek değişir
    assert (banded.diff().abs() > 0).sum().sum() < (raw.diff().abs() > 0).sum().sum()


def test_no_lookahead_future_prices_do_not_change_past_targets():
    closes = _closes(seed=6)
    mem = _members(closes)
    trial = xs.TRIALS["U-LS"]
    base = xs.daily_targets(closes, mem, trial)
    cut = closes.index[300]
    shocked = closes.copy()
    shocked.loc[cut:] *= np.linspace(1, 5, len(shocked.loc[cut:]))[:, None]
    changed = xs.daily_targets(shocked, mem, trial)
    pd.testing.assert_frame_equal(base.loc[: closes.index[299]], changed.loc[: closes.index[299]])


def test_constant_signal_benchmark_is_long_everything():
    closes = _closes(seed=7, drift=-0.004)
    e = xs.daily_targets(closes, _members(closes), xs.BENCHMARK)
    live = e[e.abs().sum(axis=1) > 0]
    assert len(live) > 100 and (live > 0).all().all()


def test_funding_filter_halves_long_above_threshold_only():
    closes = _closes(seed=8, drift=0.005)
    mem = _members(closes)
    hot = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    hot["S1USDT"] = 0.50  # yıllık %50 funding -> long yarıya
    base = xs.daily_targets(closes, mem, xs.TRIALS["U-LF"], band=None)
    filt = xs.daily_targets(closes, mem, xs.TRIALS["U-LF-F"], funding_ann=hot, band=None)
    long_days = base["S1USDT"] > 0
    assert long_days.sum() > 50
    np.testing.assert_allclose(filt.loc[long_days, "S1USDT"], 0.5 * base.loc[long_days, "S1USDT"])
    others = [c for c in closes.columns if c != "S1USDT"]
    pd.testing.assert_frame_equal(filt[others], base[others])


def test_funding_filter_trial_requires_funding():
    closes = _closes()
    with pytest.raises(ValueError, match="funding"):
        xs.daily_targets(closes, _members(closes), xs.TRIALS["U-LS-F"])


def test_trials_registry_matches_preregistration():
    assert set(xs.TRIALS) == {"U-LF", "U-LS", "U-LF-F", "U-LS-F"}
    assert xs.TARGET_VOL == 0.30 and xs.GROSS_CAP == 2.0 and xs.BAND == 0.25
    assert xs.ENSEMBLE_LOOKBACKS == (20, 40, 80, 160)


# --- review düzeltmeleri ------------------------------------------------------------------------


def test_k36_undefined_signal_member_stays_in_normalization_denominator():
    """K-36: normalizasyon σ'sı tanımlı TÜM üyeler üzerinden; sinyali tanımsız üye flat ama
    paydada kalır (code-reviewer MEDIUM)."""
    w = xs.raw_weights(pd.Series([1.0, np.nan]), pd.Series([0.5, 0.5]))
    assert w.tolist() == [0.5, 0.0]


def test_gross_cap_float_noise_does_not_rescale():
    t = np.array([1.0, 1.0 + 1e-15])
    assert (xs.cap_gross(t) == t).all()
    assert np.abs(xs.cap_gross(np.array([2.0, 1.0]))).sum() == pytest.approx(2.0)


def test_funding_only_for_members_with_price_delisted_member_does_not_raise():
    """code-reviewer HIGH: ay ortasında delist olan üye ay sonuna kadar members=True kalır;
    fiyatı olmayan günlerde funding istenmemeli (yoksa F denemeleri çöker)."""
    days = pd.date_range("2021-01-01", periods=40, freq="1D", tz="UTC")
    closes = pd.DataFrame({"AUSDT": 1.0, "BUSDT": 1.0}, index=days)
    closes.loc[days[25] :, "BUSDT"] = np.nan  # B 26. günde delist
    members = pd.DataFrame(True, index=days, columns=closes.columns)
    stamps = pd.date_range("2020-12-20", "2021-02-15", freq="8h", tz="UTC")
    fa = pd.DataFrame({"funding_rate": 0.0001}, index=stamps)
    fb = fa[fa.index < days[25]]
    out = xs.funding_for_members({"AUSDT": fa, "BUSDT": fb}, members, closes)
    assert out["BUSDT"].iloc[25:].isna().all() and out["BUSDT"].iloc[:24].notna().all()
    assert out["AUSDT"].notna().all()
