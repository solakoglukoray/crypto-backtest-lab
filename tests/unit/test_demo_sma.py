import numpy as np
import pandas as pd

from kripto_lab.strategies import demo_sma


def _bars(n_days=260, seed=0):
    rng = np.random.default_rng(seed)
    n = n_days * 24
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC", name="open_time")
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=idx
    )


def test_flat_until_200_daily_closes_available():
    bars = _bars()
    pos = demo_sma.positions(bars, window_days=200)
    # 200. günün kapanışı = gün 199'un 23:00 barının kapanışı
    first_possible = bars.index[0] + pd.Timedelta(days=199, hours=23)
    assert (pos[pos.index < first_possible] == 0).all()
    assert set(pos.unique()) <= {0.0, 1.0}


def test_signal_changes_only_at_daily_close_bar():
    pos = demo_sma.positions(_bars(seed=1), window_days=20)
    changes = pos.index[pos.diff().fillna(0) != 0]
    assert len(changes) > 0
    assert all(t.hour == 23 for t in changes)


def test_matches_manual_daily_computation():
    bars = _bars(seed=2)
    pos = demo_sma.positions(bars, window_days=20)
    daily_close = bars["close"].resample("1D").last()
    sma = daily_close.rolling(20).mean()
    expected = (daily_close > sma).astype(float)
    at_close = pos[pos.index.hour == 23]
    np.testing.assert_array_equal(at_close.to_numpy(), expected.to_numpy())


def test_no_lookahead_future_prices_do_not_change_past_signal():
    bars = _bars(seed=3)
    base = demo_sma.positions(bars, window_days=20)
    cut = bars.index[24 * 100 + 23]  # gün 100'ün kapanış barı
    bars2 = bars.copy()
    bars2.loc[bars2.index > cut, ["open", "high", "low", "close"]] *= 3.0
    alt = demo_sma.positions(bars2, window_days=20)
    pd.testing.assert_series_equal(base[base.index <= cut], alt[alt.index <= cut])


def test_d15_partial_first_day_is_not_counted():
    """D-15: seri gün ortasında başlarsa o eksik gün SMA penceresine sayılmaz.

    Sürekli yükselen fiyat: SMA hazır olduğu ilk kapanışta sinyal 1 olur. Eksik ilk gün
    sayılırsa sinyal bir gün erken (gün 19'un kapanışında) gelir."""
    n = 30 * 24
    idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC", name="open_time")
    close = pd.Series(np.linspace(100, 200, n), index=idx)
    full = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
    bars = full[full.index >= idx[0] + pd.Timedelta(hours=5)]  # ilk gün 05:00'te başlar
    pos = demo_sma.positions(bars, window_days=20)
    first_signal = pos.index[pos > 0][0]
    # tam günler gün 1..20 -> ilk sinyal gün 20'nin (0 tabanlı) 23:00 barı
    assert first_signal == idx[0] + pd.Timedelta(days=20, hours=23)
