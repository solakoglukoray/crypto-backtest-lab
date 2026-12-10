import numpy as np
import pandas as pd
import pytest

from kripto_lab import config
from kripto_lab.backtest import engine
from kripto_lab.backtest.engine import CostModel, liquidation_price, simulate

FEE = 0.0005
SLIP = 2.0 / 1e4
COST = FEE + SLIP


def make_bars(closes, start="2021-01-01", opens=None, highs=None, lows=None):
    closes = np.asarray(closes, dtype=float)
    opens = np.r_[closes[0], closes[:-1]] if opens is None else np.asarray(opens, float)
    highs = np.maximum(opens, closes) if highs is None else np.asarray(highs, float)
    lows = np.minimum(opens, closes) if lows is None else np.asarray(lows, float)
    idx = pd.date_range(start, periods=len(closes), freq="1h", tz="UTC", name="open_time")
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=idx)


def const_pos(bars, value):
    return pd.Series(float(value), index=bars.index)


def random_walk(n=5000, seed=0, vol=0.01):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))


# --- temel davranış -------------------------------------------------------------------------


def test_zero_position_gives_zero_return_and_no_costs():
    bars = make_bars(random_walk(500))
    res = simulate(bars, bars, const_pos(bars, 0))
    assert np.allclose(res.equity.to_numpy(), 1.0)
    assert res.ledger[["fee", "slippage", "funding"]].to_numpy().sum() == 0
    assert res.n_trades == 0


def test_constant_long_1x_equals_buy_and_hold_minus_costs():
    bars = make_bars(random_walk(800, seed=1))
    res = simulate(
        bars,
        bars,
        const_pos(bars, 1),
        leverage=1.0,
        costs=CostModel(fee_rate=FEE, slippage_bps=2.0),
    )
    bh = engine.buy_and_hold_equity(bars)
    expected_final = bars["close"].iloc[-1] / bars["open"].iloc[1] - COST
    assert res.equity.iloc[-1] == pytest.approx(expected_final, rel=1e-12)
    assert res.equity.iloc[-1] == pytest.approx(bh.iloc[-1] - COST, rel=1e-12)
    assert res.n_trades == 1
    assert res.ledger["fee"].sum() == pytest.approx(FEE)
    assert res.ledger["slippage"].sum() == pytest.approx(SLIP)


def test_first_bar_never_traded_signal_executes_next_open():
    bars = make_bars([100, 110, 120])
    res = simulate(bars, bars, const_pos(bars, 1), costs=CostModel(fee_rate=0, slippage_bps=0))
    assert res.equity.iloc[0] == 1.0
    assert res.trades.index[0] == bars.index[1]
    assert res.trades["price"].iloc[0] == bars["open"].iloc[1]


# --- lookahead ----------------------------------------------------------------------------


def test_cheating_strategy_cannot_profit_from_current_bar():
    """Her bar ±%1 hareket edip bir sonraki barda tersine döner.

    'Hileli' strateji t barının kendi hareketini (kapanışta) görür: pos_t = sign(C_t - O_t).
    Motor t'yi t'ye uygulasaydı her barda %1 kazanırdı. Doğru motor t+1'e uygular ve kaybeder.
    """
    n = 400
    moves = np.where(np.arange(n) % 2 == 0, 1.01, 1 / 1.01)
    closes = 100 * np.cumprod(moves)
    bars = make_bars(closes)
    cheat = np.sign(bars["close"] - bars["open"])
    res = simulate(bars, bars, cheat, costs=CostModel(fee_rate=0, slippage_bps=0))
    assert res.equity.iloc[-1] < 1.0
    naive = (1 + cheat * (bars["close"] / bars["open"] - 1)).prod()
    assert naive > 10  # naif (hatalı) bir motorun üreteceği sahte kâr


def test_cheating_strategy_on_random_walk_has_no_edge():
    bars = make_bars(random_walk(20000, seed=7))
    cheat = np.sign(bars["close"] - bars["open"])
    res = simulate(bars, bars, cheat, costs=CostModel(fee_rate=0, slippage_bps=0))
    log_ret = np.log(res.equity).diff().dropna()
    sharpe = log_ret.mean() / log_ret.std() * np.sqrt(8760)
    assert abs(sharpe) < 2.0  # ~3 sigma (20k bar)


def test_equity_up_to_t_independent_of_future_positions_and_prices():
    bars = make_bars(random_walk(300, seed=3))
    pos = pd.Series(np.sign(np.sin(np.arange(300) / 7.0)), index=bars.index)
    base = simulate(bars, bars, pos).equity
    t = 150
    pos2 = pos.copy()
    pos2.iloc[t:] = -pos2.iloc[t:]
    bars2 = bars.copy()
    bars2.iloc[t + 1 :] *= 1.5
    alt = simulate(bars2, bars2, pos2).equity
    pd.testing.assert_series_equal(base.iloc[: t + 1], alt.iloc[: t + 1])


# --- likidasyon (mark price) -------------------------------------------------------------


def test_liquidation_price_formula():
    lp = liquidation_price(100.0, side=1, leverage=3.0, mmr=0.005)
    assert lp == pytest.approx(100 * (1 - 1 / 3) / (1 - 0.005))
    sp = liquidation_price(100.0, side=-1, leverage=3.0, mmr=0.005)
    assert sp == pytest.approx(100 * (1 + 1 / 3) / (1 + 0.005))


def _crash_case(mark_low_drop, last_low_drop):
    closes = [100.0] * 6
    lows = [100.0] * 6
    lows[3] = 100 * (1 - last_low_drop)
    bars = make_bars(closes, lows=lows)
    mark = bars.copy()
    mark["low"] = 100.0
    mark.iloc[3, mark.columns.get_loc("low")] = 100 * (1 - mark_low_drop)
    return bars, mark


def test_3x_long_liquidated_when_mark_drops_34pct():
    bars, mark = _crash_case(mark_low_drop=0.34, last_low_drop=0.34)
    res = simulate(
        bars,
        mark,
        const_pos(bars, 1),
        leverage=3.0,
        costs=CostModel(fee_rate=FEE, slippage_bps=2.0),
    )
    assert res.n_liquidations == 1
    assert res.ledger["liquidated"].iloc[3]
    # marj = özsermayenin tamamı (pozisyon 1 * kaldıraç 3, marj = notional/3) -> hepsi kaybedilir;
    # kayıp cüzdan bakiyesini aşamaz (izole marjin) -> özsermaye 0
    assert res.equity.iloc[3] == pytest.approx(0.0, abs=1e-12)
    assert (res.ledger["exposure"].iloc[3:] == 0).all()  # sinyal değişmeden yeniden girilmez


def test_3x_long_survives_32pct_mark_drop():
    bars, mark = _crash_case(mark_low_drop=0.32, last_low_drop=0.32)
    res = simulate(bars, mark, const_pos(bars, 1), leverage=3.0)
    assert res.n_liquidations == 0


def test_last_price_touches_liquidation_but_mark_does_not():
    bars, mark = _crash_case(mark_low_drop=0.10, last_low_drop=0.40)
    res = simulate(bars, mark, const_pos(bars, 1), leverage=3.0)
    assert res.n_liquidations == 0
    assert res.equity.iloc[-1] > 0.99


def test_short_liquidated_by_mark_high():
    closes = [100.0] * 5
    bars = make_bars(closes)
    mark = bars.copy()
    mark.iloc[2, mark.columns.get_loc("high")] = 135.0
    res = simulate(bars, mark, const_pos(bars, -1), leverage=3.0)
    assert res.n_liquidations == 1


def test_partial_position_liquidation_loses_only_its_margin():
    bars, mark = _crash_case(mark_low_drop=0.40, last_low_drop=0.40)
    res = simulate(
        bars, mark, const_pos(bars, 0.5), leverage=3.0, costs=CostModel(fee_rate=0, slippage_bps=0)
    )
    assert res.equity.iloc[3] == pytest.approx(0.5)


def test_reentry_after_liquidation_only_on_signal_change():
    bars, mark = _crash_case(mark_low_drop=0.40, last_low_drop=0.40)
    pos = const_pos(bars, 0.5)
    pos.iloc[4] = 1.0  # bar 4 kapanışında hedef değişir -> bar 5 açılışında yeniden giriş
    res = simulate(bars, mark, pos, leverage=3.0, costs=CostModel(fee_rate=0, slippage_bps=0))
    assert res.ledger["exposure"].iloc[4] == 0
    assert res.ledger["exposure"].iloc[5] == pytest.approx(3.0)
    assert res.equity.iloc[5] == pytest.approx(0.5)


# --- maliyetler / funding ---------------------------------------------------------------


def test_turnover_costs_on_partial_reduction_and_flip():
    bars = make_bars([100.0] * 6)
    pos = pd.Series([1, 1, 0.5, 0.5, -1, -1], index=bars.index, dtype=float)
    res = simulate(bars, bars, pos, costs=CostModel(fee_rate=FEE, slippage_bps=2.0))
    # Notional değişimleri (özsermaye ~1): +1, -0.5, -1.5
    assert res.ledger["fee"].sum() == pytest.approx(FEE * 3.0, rel=1e-3)
    assert res.n_trades == 3


def test_funding_irregular_intervals_8h_4h_1h():
    bars = make_bars([100.0] * 30)
    t0 = bars.index[0]
    hours = [0, 1, 9, 17, 21, 25, 26, 27]  # 0 ve 1: pozisyon yokken/işlemden önce -> ödeme yok
    rates = [0.01, 0.01, 0.0001, 0.0002, -0.0003, 0.0004, 0.0005, -0.0006]
    fund = pd.DataFrame(
        {"funding_rate": rates},
        index=pd.DatetimeIndex([t0 + pd.Timedelta(hours=h) for h in hours], name="funding_time"),
    )
    long_ = simulate(
        bars, bars, const_pos(bars, 1), funding=fund, costs=CostModel(fee_rate=0, slippage_bps=0)
    )
    paid = sum(rates[2:])
    assert long_.ledger["funding"].sum() == pytest.approx(paid)
    assert long_.equity.iloc[-1] == pytest.approx(1 - paid)
    short = simulate(
        bars, bars, const_pos(bars, -1), funding=fund, costs=CostModel(fee_rate=0, slippage_bps=0)
    )
    assert short.equity.iloc[-1] == pytest.approx(1 + paid)
    charged_at = long_.ledger.index[long_.ledger["funding"] != 0]
    assert [int((t - t0) / pd.Timedelta(hours=1)) for t in charged_at] == hours[2:]


def test_funding_uses_mark_price_and_scales_with_leverage():
    bars = make_bars([100.0] * 12)
    mark = bars.copy()
    mark["open"] = 101.0
    fund = pd.DataFrame(
        {"funding_rate": [0.001]},
        index=pd.DatetimeIndex([bars.index[5]], name="funding_time"),
    )
    res = simulate(
        bars,
        mark,
        const_pos(bars, 1),
        leverage=2.0,
        funding=fund,
        costs=CostModel(fee_rate=0, slippage_bps=0),
    )
    q = 2.0 / 100.0
    assert res.ledger["funding"].sum() == pytest.approx(q * 101.0 * 0.001)


# --- girdi doğrulama --------------------------------------------------------------------


def test_rejects_position_out_of_range():
    bars = make_bars([100.0] * 5)
    with pytest.raises(ValueError):
        simulate(bars, bars, const_pos(bars, 1.5))


def test_rejects_leverage_out_of_k06_range():
    bars = make_bars([100.0] * 5)
    with pytest.raises(ValueError):
        simulate(bars, bars, const_pos(bars, 1), leverage=5.0)


def test_rejects_misaligned_position_index():
    bars = make_bars([100.0] * 5)
    with pytest.raises(ValueError):
        simulate(bars, bars, const_pos(bars, 1).iloc[1:])


def test_rejects_missing_mark_price():
    bars = make_bars([100.0] * 5)
    mark = bars.iloc[:-1]
    with pytest.raises(ValueError):
        simulate(bars, mark, const_pos(bars, 1))


def test_nan_position_treated_as_flat():
    bars = make_bars([100.0, 110.0, 120.0])
    pos = pd.Series([np.nan, np.nan, 1.0], index=bars.index)
    res = simulate(bars, bars, pos)
    assert res.n_trades == 0


# --- run_backtest: metrikler + benchmark + deneme defteri -------------------------------


def test_run_backtest_logs_trial_and_reports_benchmark():
    bars = make_bars(random_walk(1000, seed=5))
    report = engine.run_backtest(
        bars,
        bars,
        const_pos(bars, 1),
        engine.BacktestConfig(
            symbol="TEST", strategy="const_long", allow_no_funding=True, params={"x": 1}
        ),
    )
    assert set(report.metrics) >= {"sharpe", "max_drawdown", "n_trades", "cagr", "calmar"}
    assert "sharpe" in report.benchmarks["buy_and_hold"]
    import csv

    with config.TRIALS_PATH.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["strategy"] == "const_long" and rows[0]["params"] == '{"x": 1}'
    assert float(rows[0]["sharpe"]) == pytest.approx(report.metrics["sharpe"])


def test_run_backtest_can_skip_logging():
    bars = make_bars(random_walk(100, seed=5))
    engine.run_backtest(
        bars,
        bars,
        const_pos(bars, 0),
        engine.BacktestConfig(symbol="T", strategy="s", log_trial=False, allow_no_funding=True),
    )
    assert not config.TRIALS_PATH.exists()


# --- sessiz hata regresyonları ------------------------------------------------------------


def test_nan_position_after_warmup_rejected():
    bars = make_bars([100.0] * 5)
    pos = pd.Series([np.nan, 1.0, np.nan, 1.0, 1.0], index=bars.index)
    with pytest.raises(ValueError, match="NaN"):
        simulate(bars, bars, pos)


@pytest.mark.parametrize("bad", [np.nan, 0.0, -1.0])
def test_rejects_non_positive_or_nan_prices(bad):
    bars = make_bars([100.0] * 5)
    bars.iloc[2, bars.columns.get_loc("open")] = bad
    with pytest.raises(ValueError, match="fiyat"):
        simulate(bars, bars.fillna(100.0), const_pos(bars, 1))


def test_run_backtest_requires_funding_unless_explicitly_allowed():
    bars = make_bars(random_walk(100, seed=5))
    with pytest.raises(ValueError, match="funding"):
        engine.run_backtest(
            bars, bars, const_pos(bars, 1), engine.BacktestConfig(symbol="T", strategy="s")
        )


def test_funding_must_cover_backtest_period():
    bars = make_bars([100.0] * 48)
    fund = pd.DataFrame(
        {"funding_rate": [0.0001]},
        index=pd.DatetimeIndex([bars.index[0]], name="funding_time"),
    )
    with pytest.raises(ValueError, match="kapsam"):
        simulate(bars, bars, const_pos(bars, 1), funding=fund)


def test_equity_matches_independent_mark_to_market_reference():
    """Rastgele hedefler (artırma/azaltma/yön değiştirme) + hareketli fiyat, ücretsiz.

    Referans: her barda özsermaye = önceki özsermaye + q * fiyat değişimi; q yalnızca
    hedef değiştiğinde açılışta yeniden hesaplanır. _fill muhasebesini bağımsız doğrular.
    """
    rng = np.random.default_rng(11)
    bars = make_bars(random_walk(3000, seed=11, vol=0.004))
    pos = pd.Series(rng.choice([-1, -0.5, 0, 0.3, 1], size=3000), index=bars.index)
    pos = pos.where(rng.random(3000) < 0.05).ffill().fillna(0.0)
    res = simulate(bars, bars, pos, leverage=2.0, costs=CostModel(fee_rate=0, slippage_bps=0))
    o, c = bars["open"].to_numpy(), bars["close"].to_numpy()
    target = np.r_[0.0, pos.to_numpy()[:-1]] * 2.0
    eq, q, prev_close, held = 1.0, 0.0, o[0], 0.0
    ref = []
    for i in range(len(bars)):
        eq += q * (o[i] - prev_close)
        if target[i] != held:
            q, held = target[i] * eq / o[i], target[i]
        eq += q * (c[i] - o[i])
        prev_close = c[i]
        ref.append(eq)
    assert res.n_liquidations == 0
    np.testing.assert_allclose(res.equity.to_numpy(), ref, rtol=1e-10)


# --- D-3: funding izole marjı etkiler -------------------------------------------------------


def _slow_decline(n=2000, step=0.0002):
    closes = 100 * (1 - step * np.arange(n))
    return make_bars(closes)


def _first_liq(res):
    hits = np.flatnonzero(res.ledger["liquidated"].to_numpy())
    return int(hits[0]) if len(hits) else None


def test_d3_positive_funding_drains_margin_and_liquidates_earlier():
    bars = _slow_decline()
    stamps = bars.index[::8]
    fund = pd.DataFrame(
        {"funding_rate": 0.001}, index=pd.DatetimeIndex(stamps, name="funding_time")
    )
    no_f = simulate(
        bars, bars, const_pos(bars, 1), leverage=3.0, costs=CostModel(fee_rate=0, slippage_bps=0)
    )
    with_f = simulate(
        bars,
        bars,
        const_pos(bars, 1),
        leverage=3.0,
        funding=fund,
        costs=CostModel(fee_rate=0, slippage_bps=0),
    )
    assert _first_liq(no_f) is not None and _first_liq(with_f) is not None
    assert _first_liq(with_f) < _first_liq(no_f)


def test_d3_received_funding_adds_margin_and_delays_liquidation():
    bars = _slow_decline()
    fund = pd.DataFrame(
        {"funding_rate": -0.001}, index=pd.DatetimeIndex(bars.index[::8], name="funding_time")
    )
    no_f = simulate(
        bars, bars, const_pos(bars, 1), leverage=3.0, costs=CostModel(fee_rate=0, slippage_bps=0)
    )
    with_f = simulate(
        bars,
        bars,
        const_pos(bars, 1),
        leverage=3.0,
        funding=fund,
        costs=CostModel(fee_rate=0, slippage_bps=0),
    )
    assert _first_liq(with_f) is None or _first_liq(with_f) > _first_liq(no_f)


def test_d3_liquidation_price_from_margin_matches_leverage_formula():
    for side in (1, -1):
        a = liquidation_price(100.0, side=side, leverage=3.0, mmr=0.005)
        b = engine.liquidation_price_from_margin(
            100.0, qty=2.0, margin=2.0 * 100 / 3, side=side, mmr=0.005
        )
        assert a == pytest.approx(b)
    # marj azalınca long likidasyon fiyatı yükselir
    lo = engine.liquidation_price_from_margin(100.0, qty=1.0, margin=30.0, side=1, mmr=0.005)
    hi = engine.liquidation_price_from_margin(100.0, qty=1.0, margin=20.0, side=1, mmr=0.005)
    assert hi > lo


# --- D-4: likidasyon ücreti -----------------------------------------------------------------


@pytest.mark.parametrize("fee_frac", [0.0, 0.5, 1.0])
def test_d4_liquidation_fee_takes_fraction_of_remaining_margin(fee_frac):
    bars, mark = _crash_case(mark_low_drop=0.40, last_low_drop=0.40)
    res = simulate(
        bars,
        mark,
        const_pos(bars, 0.5),
        leverage=3.0,
        costs=CostModel(fee_rate=0, slippage_bps=0, liquidation_fee_rate=fee_frac),
    )
    q, margin = 0.5 * 3 / 100, 0.5
    lp = liquidation_price(100.0, side=1, leverage=3.0, mmr=0.005)
    remaining = margin + q * (lp - 100.0)
    expected = 1.0 - margin + (1 - fee_frac) * remaining
    assert res.equity.iloc[3] == pytest.approx(expected)
    assert res.ledger["liquidation_fee"].sum() == pytest.approx(fee_frac * remaining)


def test_d4_default_liquidation_fee_is_conservative_full_margin_loss():
    assert config.LIQUIDATION_FEE_RATE == 1.0
    bars, mark = _crash_case(mark_low_drop=0.40, last_low_drop=0.40)
    res = simulate(
        bars, mark, const_pos(bars, 0.5), leverage=3.0, costs=CostModel(fee_rate=0, slippage_bps=0)
    )
    assert res.equity.iloc[3] == pytest.approx(0.5)


def test_d4_liquidation_fee_rate_validated():
    with pytest.raises(ValueError):
        CostModel(liquidation_fee_rate=1.5)


# --- D-5: funding damgası veri boşluğuna düşerse açık hata ----------------------------------


def test_d5_funding_stamp_inside_data_gap_raises():
    bars = make_bars([100.0] * 20).drop(index=make_bars([100.0] * 20).index[5:8])
    fund = pd.DataFrame(
        {"funding_rate": [0.0001, 0.0001, 0.0001]},
        index=pd.DatetimeIndex(
            [bars.index[0], bars.index[0] + pd.Timedelta(hours=6), bars.index[-1]],
            name="funding_time",
        ),
    )
    with pytest.raises(ValueError, match="boşlu"):
        simulate(bars, bars, const_pos(bars, 1), funding=fund)


# --- D-7: perp buy-and-hold kıyası ------------------------------------------------------------


def test_d7_report_has_spot_and_perp_buy_and_hold():
    bars = make_bars(random_walk(600, seed=9))
    fund = pd.DataFrame(
        {"funding_rate": 0.0002}, index=pd.DatetimeIndex(bars.index[::8], name="funding_time")
    )
    rep = engine.run_backtest(
        bars,
        bars,
        const_pos(bars, 0),
        engine.BacktestConfig(symbol="T", strategy="flat", log_trial=False),
        funding=fund,
    )
    assert set(rep.benchmarks) == {"buy_and_hold", "perp_buy_and_hold"}
    spot = rep.benchmarks["buy_and_hold"]
    perp = rep.benchmarks["perp_buy_and_hold"]
    ref = simulate(bars, bars, const_pos(bars, 1), leverage=1.0, funding=fund)
    assert perp["total_return"] == pytest.approx(ref.equity.iloc[-1] - 1)
    assert perp["funding_paid"] == pytest.approx(ref.ledger["funding"].sum())
    assert perp["total_return"] < spot["total_return"]  # maliyet + pozitif funding


def test_run_backtest_writes_to_given_trials_path(tmp_path):
    bars = make_bars(random_walk(100, seed=5))
    path = tmp_path / "demo_trials.csv"
    engine.run_backtest(
        bars,
        bars,
        const_pos(bars, 0),
        engine.BacktestConfig(symbol="T", strategy="s", allow_no_funding=True, trials_path=path),
    )
    assert path.exists() and not config.TRIALS_PATH.exists()


def test_interior_funding_hole_raises():
    """Uçlar kapsanıyor ama ortada 8 saatten uzun funding boşluğu var -> sessiz sıfır değil, hata."""
    bars = make_bars([100.0] * 60)
    stamps = [bars.index[0], bars.index[8], bars.index[40], bars.index[56]]  # 8 -> 40: 32 saat
    fund = pd.DataFrame(
        {"funding_rate": 0.0001}, index=pd.DatetimeIndex(stamps, name="funding_time")
    )
    with pytest.raises(ValueError, match="funding"):
        simulate(bars, bars, const_pos(bars, 1), funding=fund)


def test_run_backtest_without_benchmarks_skips_perp_sim():
    bars = make_bars(random_walk(100, seed=5))
    rep = engine.run_backtest(
        bars,
        bars,
        const_pos(bars, 0),
        engine.BacktestConfig(
            symbol="T", strategy="s", allow_no_funding=True, log_trial=False, with_benchmarks=False
        ),
    )
    assert rep.benchmarks == {}


def test_liquidation_never_leaves_negative_equity_with_fees():
    """1x long + giriş ücreti + funding marjı eritir -> likidasyon sonrası özsermaye < 0 olmamalı.

    Gerçek veride görülen hata: marj = notional/kaldıraç ücret düşülmeden kuruluyordu,
    marj cüzdanı aşıyordu ve likidasyon sonrası özsermaye -0.0007 kalıyordu.
    """
    bars = make_bars([100.0] * 80)
    stamps = bars.index[::8]
    fund = pd.DataFrame({"funding_rate": 0.15}, index=pd.DatetimeIndex(stamps, name="funding_time"))
    res = simulate(
        bars,
        bars,
        const_pos(bars, 1),
        funding=fund,
        costs=CostModel(fee_rate=0.0005, slippage_bps=2),
    )
    assert res.n_liquidations == 1
    assert res.equity.min() >= 0.0
    assert res.equity.iloc[-1] == pytest.approx(0.0, abs=1e-12)  # ücret oranı 1.0: kalan marj gider


# --- D-11: maliyet modeli tek nesnede -----------------------------------------------------------


def test_d11_cost_model_defaults_come_from_config():
    c = CostModel()
    assert c.fee_rate == config.TAKER_FEE
    assert c.slippage_bps == config.SLIPPAGE_BPS
    assert c.mmr == config.MAINTENANCE_MARGIN_RATE
    assert c.liquidation_fee_rate == config.LIQUIDATION_FEE_RATE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fee_rate": -0.001},
        {"slippage_bps": -1},
        {"mmr": 1.0},
        {"mmr": -0.1},
        {"liquidation_fee_rate": -0.1},
        {"fee_rate": float("nan")},
    ],
)
def test_d11_cost_model_validates(kwargs):
    with pytest.raises(ValueError):
        CostModel(**kwargs)


def test_d11_cost_model_is_used_by_simulate_and_run_backtest():
    bars = make_bars(random_walk(300, seed=3))
    cheap = CostModel(fee_rate=0.0, slippage_bps=0.0)
    dear = CostModel(fee_rate=0.001, slippage_bps=10.0)
    a = simulate(bars, bars, const_pos(bars, 1), costs=cheap)
    b = simulate(bars, bars, const_pos(bars, 1), costs=dear)
    assert a.ledger["fee"].sum() == 0.0
    assert b.ledger["fee"].sum() == pytest.approx(0.001)
    rep = engine.run_backtest(
        bars,
        bars,
        const_pos(bars, 1),
        engine.BacktestConfig(
            symbol="T", strategy="s", allow_no_funding=True, log_trial=False, costs=dear
        ),
    )
    assert rep.metrics["fees_paid"] == pytest.approx(0.001)
    assert rep.benchmarks["perp_buy_and_hold"]["fees_paid"] == pytest.approx(0.001)


def test_d11_simulate_rejects_loose_cost_kwargs():
    bars = make_bars([100.0] * 5)
    with pytest.raises(TypeError):
        simulate(bars, bars, const_pos(bars, 1), fee_rate=0.0)  # type: ignore[call-arg]


# --- D-14: iflas işareti ----------------------------------------------------------------------


def _bankrupt_case():
    bars = make_bars([100.0] * 80)
    fund = pd.DataFrame(
        {"funding_rate": 0.15}, index=pd.DatetimeIndex(bars.index[::8], name="funding_time")
    )
    return bars, fund


def test_d14_equity_zero_sets_bankrupt_flag_and_stops():
    bars, fund = _bankrupt_case()
    res = simulate(bars, bars, const_pos(bars, 1), funding=fund)
    assert res.bankrupt is True
    t0 = res.bankrupt_at
    assert t0 is not None and t0 in bars.index
    after = res.equity[res.equity.index >= t0]
    assert (after == 0.0).all()
    later = res.ledger[res.ledger.index > t0]
    assert later[["fee", "slippage", "funding", "exposure"]].to_numpy().sum() == 0.0
    assert (res.trades.index <= t0).all()


def test_d14_bankrupt_flag_in_metrics_and_false_normally():
    bars, fund = _bankrupt_case()
    rep = engine.run_backtest(
        bars,
        bars,
        const_pos(bars, 1),
        engine.BacktestConfig(symbol="T", strategy="s", log_trial=False),
        funding=fund,
    )
    assert rep.metrics["bankrupt"] is True
    assert rep.metrics["bankrupt_at"] == str(rep.sim.bankrupt_at)
    ok = simulate(
        make_bars(random_walk(200)),
        make_bars(random_walk(200)),
        const_pos(make_bars(random_walk(200)), 0),
    )
    assert ok.bankrupt is False and ok.bankrupt_at is None
