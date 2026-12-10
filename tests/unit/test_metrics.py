import numpy as np
import pandas as pd
import pytest

from kripto_lab.backtest import metrics


def _eq(values, start="2021-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="1h", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def test_max_drawdown_includes_initial_capital():
    eq = _eq([0.8, 1.2, 0.6, 0.9])
    assert metrics.max_drawdown(eq, initial=1.0) == pytest.approx(-0.5)
    assert metrics.max_drawdown(_eq([0.8, 0.9]), initial=1.0) == pytest.approx(-0.2)


def test_total_return_and_cagr_one_year():
    n = 8766  # D-12: 365.25 günlük yıl
    eq = _eq(np.linspace(1.0, 2.0, n + 1)[1:])
    m = metrics.compute(eq, initial=1.0)
    assert m["total_return"] == pytest.approx(1.0)
    assert m["cagr"] == pytest.approx(1.0, rel=1e-3)


def test_sharpe_sortino_known_returns_hourly_frequency():
    rets = np.array([0.01, -0.005] * 500)
    eq = _eq(np.cumprod(1 + rets))
    m = metrics.compute(eq, initial=1.0, freq="1h")
    ann = np.sqrt(365.25 * 24)  # D-12
    exp_sharpe = rets.mean() / rets.std(ddof=1) * ann
    downside = np.sqrt(np.mean(np.minimum(rets, 0) ** 2))
    assert m["sharpe"] == pytest.approx(exp_sharpe)
    assert m["sortino"] == pytest.approx(rets.mean() / downside * ann)
    assert m["volatility"] == pytest.approx(rets.std(ddof=1) * ann)


def test_d8_default_sharpe_uses_daily_returns():
    """D-8: Sharpe/Sortino/vol varsayılan olarak GÜNLÜK getiriden, √365.25 ile."""
    rng = np.random.default_rng(0)
    hourly = rng.normal(0.0002, 0.004, 24 * 300)
    eq = _eq(np.cumprod(1 + hourly))
    daily = metrics.daily_returns(eq, initial=1.0)
    assert len(daily) == 300
    m = metrics.compute(eq, initial=1.0)
    r = daily.to_numpy()
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(365.25))
    assert m["volatility"] == pytest.approx(r.std(ddof=1) * np.sqrt(365.25))


def test_d8_daily_returns_compound_hourly_and_include_initial():
    eq = _eq([1.1] * 24 + [0.99] * 24)  # gün 1: +%10 (başlangıç 1.0'a göre), gün 2: -%10
    d = metrics.daily_returns(eq, initial=1.0)
    np.testing.assert_allclose(d.to_numpy(), [0.1, -0.1])
    assert list(d.index) == list(pd.date_range("2021-01-01", periods=2, freq="1D", tz="UTC"))
    h = metrics.period_returns(eq, 1.0)
    np.testing.assert_allclose(metrics.aggregate_daily(h).to_numpy(), [0.1, -0.1])


def test_d12_year_constants_consistent():
    from kripto_lab import config

    assert config.DAYS_PER_YEAR == 365.25
    assert pytest.approx(365.25 * 24) == config.HOURS_PER_YEAR
    assert pd.Timedelta(days=config.DAYS_PER_YEAR) == metrics.YEAR


def test_flat_equity_metrics_are_zero_not_nan():
    m = metrics.compute(_eq([1.0] * 50), initial=1.0)
    assert m["sharpe"] == 0.0 and m["sortino"] == 0.0 and m["max_drawdown"] == 0.0
    assert m["calmar"] == 0.0


def test_calmar():
    eq = _eq(np.r_[np.linspace(1, 0.5, 100), np.linspace(0.5, 1.5, 8661)])
    m = metrics.compute(eq, initial=1.0)
    assert m["calmar"] == pytest.approx(m["cagr"] / 0.5)


def test_wiped_out_equity_cagr_minus_one():
    m = metrics.compute(_eq([0.5, 0.0, 0.0]), initial=1.0)
    assert m["cagr"] == -1.0
    assert m["max_drawdown"] == -1.0


def _expo(values, start="2021-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="1h", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def test_holding_stats():
    exposure = _expo([0, 1, 1, 1, 0, -1, -1, 0, 0, 0])
    avg_hold_h, in_market = metrics.holding_stats(exposure)
    assert avg_hold_h == pytest.approx(2.5)  # 3 ve 2 saatlik iki dönem
    assert in_market == pytest.approx(0.5)


def test_holding_stats_flip_is_new_episode():
    assert metrics.holding_stats(_expo([1, 1, -1, -1]))[0] == pytest.approx(2.0)


def test_d5_holding_hours_include_data_gap():
    """D-5: süre bar sayısıyla değil saatle ölçülür; dönem içindeki veri boşluğu sayılır."""
    idx = pd.DatetimeIndex(
        pd.to_datetime(
            ["2021-01-01 00:00", "2021-01-01 01:00", "2021-01-01 05:00", "2021-01-01 06:00"],
            utc=True,
        )
    )
    exposure = pd.Series([1.0, 1.0, 1.0, 0.0], index=idx)
    assert metrics.holding_stats(exposure)[0] == pytest.approx(6.0)  # 00:00 -> 06:00


def test_cagr_short_window_huge_gain_does_not_overflow():
    m = metrics.compute(_eq([1e6, 1e12]), initial=1.0)
    assert m["cagr"] == float("inf")
