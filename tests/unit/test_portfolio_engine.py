"""G-14 çok sembollü portföy motoru (K-36): tek cüzdan, sembol başına izole marj."""

import numpy as np
import pandas as pd
import pytest

from kripto_lab.backtest import portfolio_engine as pe

START = pd.Timestamp("2021-01-01", tz="UTC")


def _bars(closes, start=START):
    closes = np.asarray(closes, float)
    idx = pd.date_range(start, periods=len(closes), freq="1h", tz="UTC")
    opens = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
        },
        index=idx,
    )


def _funding(start, hours, rate=0.0):
    idx = pd.date_range(start, periods=hours // 8 + 1, freq="8h", tz="UTC")
    return pd.DataFrame({"funding_rate": rate}, index=idx)


def _panel(series: dict, n_hours: int, funding_rate=0.0, **kw):
    bars = {s: b for s, b in series.items()}
    fund = {s: _funding(b.index[0], len(b) + 8, funding_rate) for s, b in series.items()}
    return pe.build_panel(bars, bars, fund, START, START + pd.Timedelta(hours=n_hours), **kw)


def _targets(panel, values: dict):
    t = np.zeros((len(panel.index), len(panel.symbols)))
    for s, v in values.items():
        t[:, panel.symbols.index(s)] = v
    return t


NO_COST = pe.PortfolioCosts(fee_rate=0.0, slippage_bps={}, default_slippage_bps=0.0)


def test_build_panel_aligns_symbols_and_marks_alive_segments():
    a = _bars(np.full(48, 100.0))
    b = _bars(np.full(24, 50.0), start=START + pd.Timedelta(hours=12))
    p = _panel({"AUSDT": a, "BUSDT": b}, 48)
    j = p.symbols.index("BUSDT")
    assert not p.alive[:12, j].any() and p.alive[12:36, j].all() and not p.alive[36:, j].any()
    assert p.alive[:, p.symbols.index("AUSDT")].all()


def test_interior_missing_hours_are_filled_and_not_tradable():
    a = _bars(np.linspace(100, 147, 48))
    a = a.drop(a.index[10:13])  # 3 saat eksik
    p = _panel({"AUSDT": a}, 48)
    assert p.alive[:, 0].all()
    assert not p.real[10:13, 0].any() and p.real[13:, 0].all()
    assert (p.close[10:13, 0] == p.close[9, 0]).all()
    assert p.n_filled["AUSDT"] == 3


def test_gap_over_72h_breaks_segment():
    a = _bars(np.full(200, 100.0))
    a = a.drop(a.index[50:130])  # 80 saat
    p = _panel({"AUSDT": a}, 200)
    assert p.alive[:50, 0].all() and not p.alive[50:130, 0].any() and p.alive[130:, 0].all()


def test_constant_long_gains_price_return_without_costs():
    a = _bars(np.linspace(100, 110, 25))
    p = _panel({"AUSDT": a}, 25)
    res = pe.simulate_portfolio(p, _targets(p, {"AUSDT": 1.0}), NO_COST)
    # t=0 hedefi t=0 açılışında (hedef matrisi zaten uygulama barına yerleşik)
    assert res.equity.iloc[-1] == pytest.approx(110 / 100)
    assert res.n_trades == 1


def test_delisted_symbol_position_closed_at_last_bar():
    a = _bars(np.full(48, 100.0))
    b = _bars(np.linspace(50, 60, 20))  # 20. saatte veri biter (delist)
    p = _panel({"AUSDT": a, "BUSDT": b}, 48)
    t = _targets(p, {"AUSDT": 0.5, "BUSDT": 0.5})  # hedef delist sonrasında da 0.5 (bilinmiyor)
    res = pe.simulate_portfolio(p, t, NO_COST)
    j = p.symbols.index("BUSDT")
    assert res.positions[19, j] == 0.0  # son barın kapanışında kapandı
    assert (res.positions[19:, j] == 0).all()
    assert (res.trades["reason"] == "delist").sum() == 1
    closed = res.trades[res.trades["reason"] == "delist"].iloc[0]
    assert closed["price"] == pytest.approx(60.0)
    # B'nin kârı (50 -> 60 üzerinde 0.5 maruziyet) özsermayede kalır
    assert res.equity.iloc[-1] == pytest.approx(1 + 0.5 * (60 / 50 - 1))


def test_per_symbol_slippage_2bp_btc_5bp_others():
    a = _bars(np.full(10, 100.0))
    p = _panel({"BTCUSDT": a, "XUSDT": a}, 10)
    costs = pe.PortfolioCosts(fee_rate=0.0, slippage_bps={"BTCUSDT": 2.0}, default_slippage_bps=5.0)
    res = pe.simulate_portfolio(p, _targets(p, {"BTCUSDT": 1.0, "XUSDT": 1.0}), costs)
    assert res.slippage_by_symbol["BTCUSDT"] == pytest.approx(2e-4)
    assert res.slippage_by_symbol["XUSDT"] == pytest.approx(5e-4)


def test_k36_default_costs():
    c = pe.k36_costs()
    assert c.fee_rate == 0.0005
    assert c.slippage_for("BTCUSDT") == 2.0 and c.slippage_for("ETHUSDT") == 2.0
    assert c.slippage_for("SOLUSDT") == 5.0
    assert c.leverage == 3.0


def test_liquidation_on_mark_with_isolated_margin_only_loses_that_margin():
    a = _bars(np.full(30, 100.0))
    crash = np.full(30, 100.0)
    crash[10:] = 40.0  # long için -%60: 3x izole marjda likidasyon
    b = _bars(crash)
    p = _panel({"AUSDT": a, "BUSDT": b}, 30)
    costs = pe.PortfolioCosts(
        fee_rate=0.0, slippage_bps={}, default_slippage_bps=0.0, liquidation_fee_rate=1.0
    )
    res = pe.simulate_portfolio(p, _targets(p, {"AUSDT": 0.5, "BUSDT": 0.5}), costs)
    assert res.n_liquidations == 1
    # yalnızca B'nin izole marjı (0.5/3) kaybedilir
    assert res.equity.iloc[-1] == pytest.approx(1 - 0.5 / 3, rel=1e-6)
    assert not res.bankrupt


def test_funding_paid_by_long_and_contributions_sum_to_pnl():
    a = _bars(np.linspace(100, 120, 49))
    b = _bars(np.linspace(100, 90, 49))
    p = _panel({"AUSDT": a, "BUSDT": b}, 49, funding_rate=0.001)
    costs = pe.k36_costs()
    res = pe.simulate_portfolio(p, _targets(p, {"AUSDT": 0.8, "BUSDT": -0.6}), costs)
    assert res.funding_paid > 0 and res.funding_received > 0  # long öder, short tahsil eder
    total = res.contributions.sum()
    assert total == pytest.approx(res.equity.iloc[-1] - 1.0, abs=1e-12)


def test_rebalance_sizes_on_portfolio_equity_at_open():
    a = _bars(np.r_[np.full(5, 100.0), np.full(5, 200.0)])
    b = _bars(np.full(10, 100.0))
    p = _panel({"AUSDT": a, "BUSDT": b}, 10)
    t = _targets(p, {"AUSDT": 0.5})
    t[7:, p.symbols.index("BUSDT")] = 0.5
    res = pe.simulate_portfolio(p, t, NO_COST)
    eq_open = 1 + 0.5 * (200 / 100 - 1)  # A iki katına çıktı
    j = p.symbols.index("BUSDT")
    assert res.positions[7, j] * 100.0 == pytest.approx(0.5 * eq_open)


def test_missing_funding_while_holding_raises():
    a = _bars(np.full(48, 100.0))
    fund = {"AUSDT": _funding(START, 56).drop(pd.Timestamp("2021-01-01 16:00", tz="UTC"))}
    p = pe.build_panel({"AUSDT": a}, {"AUSDT": a}, fund, START, START + pd.Timedelta(hours=48))
    with pytest.raises(ValueError, match="funding"):
        pe.simulate_portfolio(p, _targets(p, {"AUSDT": 1.0}), NO_COST)


def test_gross_leverage_and_held_count_reported():
    a = _bars(np.full(10, 100.0))
    p = _panel({"AUSDT": a, "BUSDT": a}, 10)
    res = pe.simulate_portfolio(p, _targets(p, {"AUSDT": 1.2, "BUSDT": -0.6}), NO_COST)
    assert res.gross.iloc[-1] == pytest.approx(1.8)
    assert res.n_held.iloc[-1] == 2


def test_hourly_targets_from_daily_apply_next_open_and_zero_when_dead():
    a = _bars(np.full(24 * 4, 100.0))
    b = _bars(np.full(24 * 2, 100.0))
    p = _panel({"AUSDT": a, "BUSDT": b}, 24 * 4)
    days = pd.date_range(START, periods=4, freq="1D", tz="UTC")
    daily = pd.DataFrame({"AUSDT": [0.5, 0.7, 0.7, 0.9], "BUSDT": [0.3, 0.3, 0.3, 0.3]}, index=days)
    h = pe.hourly_targets(daily, p)
    ia, ib = p.symbols.index("AUSDT"), p.symbols.index("BUSDT")
    assert (h[:24, ia] == 0).all()  # gün 0 kararı gün 1 00:00'da
    assert (h[24:48, ia] == 0.5).all() and (h[48:72, ia] == 0.7).all()
    assert (h[24:48, ib] == 0.3).all() and (h[48:, ib] == 0).all()  # B öldü


# --- review HIGH düzeltmeleri ---------------------------------------------------------------------


def test_mark_gap_over_72h_inside_alive_segment_raises():
    a = _bars(np.full(200, 100.0))
    mark = a.drop(a.index[20:120])  # mark 100 saat yok, fiyat var
    fund = {"AUSDT": _funding(START, 208)}
    with pytest.raises(ValueError, match="mark"):
        pe.build_panel({"AUSDT": a}, {"AUSDT": mark}, fund, START, START + pd.Timedelta(hours=200))


def test_short_mark_gap_is_filled_and_counted():
    a = _bars(np.full(50, 100.0))
    mark = a.drop(a.index[20:25])
    p = pe.build_panel(
        {"AUSDT": a},
        {"AUSDT": mark},
        {"AUSDT": _funding(START, 58)},
        START,
        START + pd.Timedelta(hours=50),
    )
    assert p.n_mark_filled["AUSDT"] == 5


def test_missing_single_4h_funding_stamp_while_holding_raises():
    a = _bars(np.full(48, 100.0))
    idx = pd.date_range(START, periods=15, freq="4h", tz="UTC")
    f = pd.DataFrame({"funding_rate": 0.0001}, index=idx).drop(idx[5])  # 20:00 eksik (8h boşluk)
    p = pe.build_panel(
        {"AUSDT": a}, {"AUSDT": a}, {"AUSDT": f}, START, START + pd.Timedelta(hours=48)
    )
    with pytest.raises(ValueError, match="funding"):
        pe.simulate_portfolio(p, _targets(p, {"AUSDT": 1.0}), NO_COST)


def test_funding_interval_change_4h_to_8h_is_not_missing():
    a = _bars(np.full(72, 100.0))
    idx = pd.date_range(START, periods=7, freq="4h", tz="UTC").append(
        pd.date_range(START + pd.Timedelta(hours=32), periods=6, freq="8h", tz="UTC")
    )
    f = pd.DataFrame({"funding_rate": 0.0001}, index=idx)
    p = pe.build_panel(
        {"AUSDT": a}, {"AUSDT": a}, {"AUSDT": f}, START, START + pd.Timedelta(hours=72)
    )
    res = pe.simulate_portfolio(p, _targets(p, {"AUSDT": 1.0}), NO_COST)
    assert res.funding_paid > 0


def test_position_opened_after_missing_stamp_does_not_raise():
    """Doğrulama MEDIUM: 4h sembolde 12:00 damgası eksik; pozisyon 13:00'te açılıyorsa o damga
    için borç yoktu, koşu durmamalı. 12:00'de pozisyon taşınıyorsa hata sürer."""
    a = _bars(np.full(24, 100.0))
    idx = pd.date_range(START, periods=7, freq="4h", tz="UTC")
    f = pd.DataFrame({"funding_rate": 0.0001}, index=idx).drop(idx[3])  # 12:00 eksik
    p = pe.build_panel(
        {"AUSDT": a}, {"AUSDT": a}, {"AUSDT": f}, START, START + pd.Timedelta(hours=24)
    )
    late = _targets(p, {})
    late[13:, 0] = 1.0
    res = pe.simulate_portfolio(p, late, NO_COST)
    assert res.funding_paid > 0  # 16:00 ve 20:00 damgaları ödendi
    early = _targets(p, {})
    early[10:, 0] = 1.0
    with pytest.raises(ValueError, match="funding"):
        pe.simulate_portfolio(p, early, NO_COST)


def test_zero_volume_placeholder_bars_are_missing_and_end_segment():
    """K-37 (l): delist sonrası Binance verisi sıfır hacimli, donmuş fiyatlı yer tutucu barlarla
    sürer; bunlar eksik veri sayılır -> >72 saat ise segment biter, pozisyon son GERÇEK barın
    kapanışında kapanır."""
    a = _bars(np.full(200, 100.0))
    b = _bars(np.r_[np.linspace(50, 60, 20), np.full(180, 60.0)])
    a["volume"] = 1.0
    b["volume"] = np.r_[np.ones(20), np.zeros(180)]
    p = _panel({"AUSDT": a, "BUSDT": b}, 200)
    j = p.symbols.index("BUSDT")
    assert p.alive[:20, j].all() and not p.alive[20:, j].any()
    res = pe.simulate_portfolio(p, _targets(p, {"AUSDT": 0.5, "BUSDT": 0.5}), NO_COST)
    assert (res.trades["reason"] == "delist").sum() == 1
    assert res.positions[19, j] == 0.0


def test_short_zero_volume_stretch_is_filled_not_tradable():
    a = _bars(np.full(48, 100.0))
    a["volume"] = 1.0
    a.loc[a.index[10:13], "volume"] = 0.0
    p = _panel({"AUSDT": a}, 48)
    assert p.alive[:, 0].all() and not p.real[10:13, 0].any()
