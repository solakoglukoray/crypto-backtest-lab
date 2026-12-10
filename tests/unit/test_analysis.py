"""G-04 rapor yardımcıları: rejim (G-09 hafif), yıllık getiri, defter özetleri."""

import numpy as np
import pandas as pd
import pytest

from kripto_lab import analysis


def _daily(values, start="2021-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="1D", tz="UTC"))


def test_regime_from_sma200_slope():
    up = np.linspace(100, 300, 260)
    down = np.linspace(300, 100, 260)
    flat = np.full(260, 300.0)
    close = _daily(np.r_[up, down, flat])
    reg = analysis.regimes(close)
    assert reg.iloc[:219].isna().all()  # SMA200 (199) + 20 günlük değişim
    assert reg.iloc[230] == "boğa"
    assert reg.iloc[260 + 200] == "ayı"
    assert reg.iloc[-1] == "yatay"
    assert set(reg.dropna().unique()) <= {"boğa", "ayı", "yatay"}


def test_regime_thresholds_are_one_percent():
    sma_change = pd.Series([0.011, 0.0099, -0.0099, -0.011])
    assert list(analysis.classify(sma_change)) == ["boğa", "yatay", "yatay", "ayı"]


def test_yearly_returns_compound_daily():
    r = _daily([0.1, -0.1, 0.05], start="2021-12-31")
    y = analysis.yearly_returns(r)
    assert y.loc[2021] == pytest.approx(0.1)
    assert y.loc[2022] == pytest.approx(0.9 * 1.05 - 1)


def test_regime_table_annualizes_mean_and_counts_days():
    r = _daily([0.01, 0.01, -0.02, 0.0])
    reg = _daily(["boğa", "boğa", "ayı", None])
    t = analysis.regime_table(r, reg)
    assert t.loc["boğa", "gün"] == 2
    assert t.loc["boğa", "yıllık_ort_getiri"] == pytest.approx(0.01 * 365.25)
    assert t.loc["ayı", "gün"] == 1
    assert "yatay" in t.index and t.loc["yatay", "gün"] == 0


def test_regime_flag_one_regime_winner():
    t = pd.DataFrame(
        {"gün": [100, 100, 100], "yıllık_ort_getiri": [0.5, -0.1, -0.2]},
        index=["boğa", "ayı", "yatay"],
    )
    assert analysis.single_regime_winner(t) == "boğa"
    t2 = t.assign(yıllık_ort_getiri=[0.5, 0.1, -0.2])
    assert analysis.single_regime_winner(t2) is None


def test_ledger_summary_splits_funding_and_averages_leverage():
    idx = pd.date_range("2022-01-01", periods=4, freq="1h", tz="UTC")
    ledger = pd.DataFrame(
        {
            "exposure": [0.0, 2.0, -1.0, 0.0],
            "fee": [0.0, 0.01, 0.0, 0.0],
            "slippage": [0.0, 0.001, 0.0, 0.0],
            "funding": [0.0, 0.003, -0.002, 0.0],
            "liquidation_fee": 0.0,
            "liquidated": False,
        },
        index=idx,
    )
    s = analysis.ledger_summary(ledger)
    assert s["costs_paid"] == pytest.approx(0.011)
    assert s["funding_paid"] == pytest.approx(0.003)
    assert s["funding_received"] == pytest.approx(0.002)
    assert s["avg_leverage_in_market"] == pytest.approx(1.5)
    assert s["avg_leverage"] == pytest.approx(0.75)


def test_ledger_summary_flat_has_zero_leverage():
    idx = pd.date_range("2022-01-01", periods=2, freq="1h", tz="UTC")
    ledger = pd.DataFrame(
        {c: 0.0 for c in ("exposure", "fee", "slippage", "funding", "liquidation_fee")}, index=idx
    )
    assert analysis.ledger_summary(ledger)["avg_leverage_in_market"] == 0.0
