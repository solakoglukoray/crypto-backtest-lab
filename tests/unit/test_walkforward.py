import csv

import numpy as np
import pandas as pd
import pytest

from kripto_lab.validation import walkforward as wf

START = pd.Timestamp("2020-01-01", tz="UTC")
END = pd.Timestamp("2025-12-01", tz="UTC")


def test_windows_rolling_24_6_6_with_embargo():
    cfg = wf.WFConfig()
    w = wf.make_windows(START, END, cfg)
    assert [x.test_start for x in w] == list(
        pd.date_range("2022-01-01", "2025-07-01", freq="6MS", tz="UTC")
    )
    assert w[-1].test_end == END  # son pencere veri sonunda kesilir
    for x in w:
        assert x.train_start == x.test_start - pd.DateOffset(months=24)
        assert x.train_end == x.test_start - pd.Timedelta(days=7)  # embargo
        assert x.train_end <= x.test_start
    # test pencereleri uç uca, çakışmasız
    for a, b in zip(w, w[1:], strict=False):
        assert a.test_end == b.test_start


def test_window_parameters_are_configurable():
    cfg = wf.WFConfig(train_months=12, test_months=3, step_months=3, embargo=pd.Timedelta(days=2))
    w = wf.make_windows(START, pd.Timestamp("2021-07-01", tz="UTC"), cfg)
    assert [x.test_start.month for x in w] == [1, 4]
    assert w[0].train_end == pd.Timestamp("2020-12-30", tz="UTC")


def test_step_smaller_than_test_rejected():
    with pytest.raises(ValueError):
        wf.make_windows(START, END, wf.WFConfig(test_months=6, step_months=3))


def test_param_stability_metric():
    grid = [{"p": v} for v in (50, 100, 150, 200, 250)]
    stable = wf.param_stability([{"p": 100}] * 4, grid)
    assert stable["switch_rate"] == 0.0 and stable["mean_norm_jump"] == 0.0
    jumpy = wf.param_stability([{"p": 50}, {"p": 250}, {"p": 50}], grid)
    assert jumpy["switch_rate"] == 1.0
    assert jumpy["mean_norm_jump"] == pytest.approx(1.0)
    assert jumpy["n_unique"] == 2


# --- uçtan uca, sentetik veri ----------------------------------------------------------------


def _market(months=48, seed=0):
    idx = pd.date_range(
        "2020-01-01", periods=24 * 30 * months, freq="1h", tz="UTC", name="open_time"
    )
    rng = np.random.default_rng(seed)
    # gerçek trend: fiyat sürekli yükselir -> "long" parametresi her eğitimde en iyi olmalı
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.003, len(idx))))
    open_ = np.r_[close[0], close[:-1]]
    bars = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
        },
        index=idx,
    )
    fund = pd.DataFrame(
        {"funding_rate": 0.0}, index=pd.DatetimeIndex(idx[::8], name="funding_time")
    )
    return bars, fund


class _Recorder:
    """Strateji: params['side'] sabit pozisyon. Her çağrıda gördüğü son veri zamanını kaydeder."""

    def __init__(self):
        self.seen_max = []

    def __call__(self, hist, params):
        self.seen_max.append(hist.index.max())
        return pd.Series(float(params["side"]), index=hist.index)


def test_walk_forward_selects_in_sample_best_and_stitches_oos(tmp_path):
    bars, fund = _market()
    strat = _Recorder()
    grid = [{"side": -1}, {"side": 0}, {"side": 1}]
    cfg = wf.WFConfig(train_months=12, test_months=6, step_months=6, embargo=pd.Timedelta(days=7))
    trials_path = tmp_path / "demo_trials.csv"
    res = wf.walk_forward(
        bars, bars, fund, strat, grid, cfg, symbol="SYN", strategy="const", trials_path=trials_path
    )
    assert (res.windows["params"].apply(lambda p: p["side"]) == 1).all()
    assert res.oos_equity.index[0] == res.windows["test_start"].iloc[0]
    assert res.oos_equity.index[-1] < res.windows["test_end"].iloc[-1]
    assert len(res.oos_returns) == len(res.oos_equity)
    assert res.stability["switch_rate"] == 0.0
    with trials_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    n_train = sum(r["kind"] == "wf_train" for r in rows)
    assert n_train == len(res.windows) * len(grid)  # K-09: her kombinasyon kayıtlı
    assert sum(r["kind"] == "wf_oos" for r in rows) == 1


def test_walk_forward_never_shows_strategy_data_beyond_window(tmp_path):
    bars, fund = _market()
    strat = _Recorder()
    cfg = wf.WFConfig(train_months=12, test_months=6, step_months=6)
    res = wf.walk_forward(
        bars,
        bars,
        fund,
        strat,
        [{"side": 1}, {"side": -1}],
        cfg,
        symbol="S",
        strategy="c",
        trials_path=tmp_path / "t.csv",
    )
    allowed = sorted(
        set(res.windows["train_end"])
        | set(res.windows["test_start"])
        | set(res.windows["test_end"])
    )  # test_start: nedensellik sondası (yalnız geçmiş veri)
    for seen in strat.seen_max:
        assert any(seen < a and seen >= a - pd.Timedelta(hours=1) for a in allowed)


def test_oos_positions_come_from_selected_params_only(tmp_path):
    bars, fund = _market(seed=4)

    def flip_by_window(hist, params):
        return pd.Series(float(params["side"]), index=hist.index)

    cfg = wf.WFConfig(train_months=12, test_months=6, step_months=6)
    res = wf.walk_forward(
        bars,
        bars,
        fund,
        flip_by_window,
        [{"side": 1}, {"side": 0}],
        cfg,
        symbol="S",
        strategy="c",
        trials_path=tmp_path / "t.csv",
    )
    for row in res.windows.itertuples():
        seg = res.oos_positions[
            (res.oos_positions.index >= row.test_start) & (res.oos_positions.index < row.test_end)
        ]
        assert (seg == row.params["side"]).all()


# --- inceleme regresyonları -------------------------------------------------------------------


def test_month_end_start_does_not_drift():
    """Birikimli DateOffset Ağu 31 -> Şub 28 -> Ağu 28 kayması yapmamalı."""
    start = pd.Timestamp("2020-08-31", tz="UTC")
    w = wf.make_windows(start, pd.Timestamp("2024-01-01", tz="UTC"), wf.WFConfig())
    assert [x.test_start for x in w] == [
        start + pd.DateOffset(months=24 + 6 * k) for k in range(len(w))
    ]
    assert w[2].test_start == pd.Timestamp("2023-08-31", tz="UTC")


def test_non_finite_train_sharpe_raises(tmp_path, monkeypatch):
    bars, fund = _market(months=20)
    real = wf.run_backtest

    def nan_sharpe(*a, **k):
        rep = real(*a, **k)
        return rep.__class__(
            rep.sim, {**rep.metrics, "sharpe": float("nan")}, rep.benchmarks, rep.params
        )

    monkeypatch.setattr(wf, "run_backtest", nan_sharpe)
    with pytest.raises(ValueError, match="Sharpe"):
        wf.walk_forward(
            bars,
            bars,
            fund,
            _Recorder(),
            [{"side": 1}],
            wf.WFConfig(train_months=12, test_months=6, step_months=6),
            symbol="S",
            strategy="c",
            trials_path=tmp_path / "t.csv",
        )


def test_oos_returns_match_engine_equity(tmp_path):
    bars, fund = _market(months=24, seed=2)
    res = wf.walk_forward(
        bars,
        bars,
        fund,
        _Recorder(),
        [{"side": 1}],
        wf.WFConfig(train_months=12, test_months=6, step_months=6),
        symbol="S",
        strategy="c",
        trials_path=tmp_path / "t.csv",
    )
    rebuilt = (1 + res.oos_returns).cumprod()
    np.testing.assert_allclose(rebuilt.to_numpy(), res.oos_equity.to_numpy(), rtol=1e-10)


def test_step_not_equal_test_rejected_clearly():
    with pytest.raises(ValueError, match="step_months"):
        wf.make_windows(START, END, wf.WFConfig(test_months=6, step_months=9))


def test_non_causal_strategy_detected(tmp_path):
    """Tüm geçmişin ortalamasını kullanan strateji, test penceresinin geleceğini görür."""
    bars, fund = _market(months=30, seed=6)

    def peeks(hist, params):
        return 0.5 * np.sign(hist["close"] - hist["close"].mean()).astype(float)  # iflas etmesin

    with pytest.raises(ValueError, match="nedensel"):
        wf.walk_forward(
            bars,
            bars,
            fund,
            peeks,
            [{"x": 1}],
            wf.WFConfig(train_months=12, test_months=6, step_months=6),
            symbol="S",
            strategy="c",
            trials_path=tmp_path / "t.csv",
        )


def test_bankrupt_train_run_is_never_selected(tmp_path, monkeypatch):
    """İflas eden parametre (özsermaye 0'a indi) Sharpe'ı pozitif görünse bile seçilmez."""
    bars, fund = _market(months=20)
    real = wf.run_backtest

    def fake(*a, **k):
        rep = real(*a, **k)
        side = a[3].params.get("side")  # 4. argüman BacktestConfig (D-22)
        met = {**rep.metrics, "sharpe": 5.0 if side == 1 else 0.1, "bankrupt": side == 1}
        return rep.__class__(rep.sim, met, rep.benchmarks, rep.params)

    monkeypatch.setattr(wf, "run_backtest", fake)
    res = wf.walk_forward(
        bars,
        bars,
        fund,
        _Recorder(),
        [{"side": 1}, {"side": 0}],
        wf.WFConfig(train_months=12, test_months=6, step_months=6),
        symbol="S",
        strategy="c",
        trials_path=tmp_path / "t.csv",
    )
    assert (res.windows["params"].apply(lambda p: p["side"]) == 0).all()


def test_all_params_bankrupt_in_training_raises(tmp_path, monkeypatch):
    bars, fund = _market(months=20)
    real = wf.run_backtest

    def fake(*a, **k):
        rep = real(*a, **k)
        return rep.__class__(rep.sim, {**rep.metrics, "bankrupt": True}, rep.benchmarks, rep.params)

    monkeypatch.setattr(wf, "run_backtest", fake)
    with pytest.raises(ValueError, match="iflas"):
        wf.walk_forward(
            bars,
            bars,
            fund,
            _Recorder(),
            [{"side": 1}, {"side": 0}],
            wf.WFConfig(train_months=12, test_months=6, step_months=6),
            symbol="S",
            strategy="c",
            trials_path=tmp_path / "t.csv",
        )
