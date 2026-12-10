"""Deflated Sharpe Ratio (Bailey & López de Prado 2014).

Referans: makalenin "A NUMERICAL EXAMPLE" bölümü — yıllık SR=2.5, günlük 5 yıl (T=1250,
yılda 250 gözlem), N=100 deneme, V[SR]=1/2 (yıllık), çarpıklık=-3, basıklık=10 (Pearson).
Yayınlanan sonuçlar: DSR ≈ 0.90 ("only a 90% chance"); N=46 olsaydı DSR=0.9505; normal
getirilerde (0, 3) 0.95 eşiği N=88 denemeye kadar korunur.
"""

import csv

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from kripto_lab.validation import dsr

PPY = 250


def _paper(n_trials, skew=-3.0, kurt=10.0):
    return dsr.deflated_sharpe_from_stats(
        sr=2.5 / np.sqrt(PPY),
        n_obs=1250,
        skew=skew,
        kurtosis=kurt,
        n_trials=n_trials,
        var_trial_sr=0.5 / PPY,
    )


def test_paper_numerical_example_dsr():
    res = _paper(100)
    assert res.dsr == pytest.approx(0.9004, abs=5e-4)
    assert res.sr0 * np.sqrt(PPY) == pytest.approx(1.79, abs=0.01)  # yıllık eşik


def test_paper_example_with_46_trials():
    assert _paper(46).dsr == pytest.approx(0.9505, abs=5e-4)


def test_paper_example_normal_returns_threshold_at_88_trials():
    assert _paper(88, skew=0.0, kurt=3.0).dsr >= 0.95
    assert _paper(89, skew=0.0, kurt=3.0).dsr < 0.95


def test_dsr_decreases_as_trials_increase():
    values = [_paper(n).dsr for n in (1, 2, 5, 10, 50, 100, 1000, 10000)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))


def test_single_trial_dsr_equals_psr_against_zero():
    res = _paper(1)
    assert res.sr0 == 0.0
    psr = dsr.probabilistic_sharpe_ratio(2.5 / np.sqrt(PPY), 0.0, 1250, -3.0, 10.0)
    assert res.dsr == pytest.approx(psr)


def test_psr_normal_closed_form():
    sr, t = 0.05, 1000
    expected = stats.norm.cdf(sr * np.sqrt(t - 1) / np.sqrt(1 + 0.5 * sr**2))
    assert dsr.probabilistic_sharpe_ratio(sr, 0.0, t, 0.0, 3.0) == pytest.approx(expected)


def test_from_returns_uses_sample_moments_pearson_kurtosis():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.standard_t(5, 5000) * 0.01 + 0.001)
    res = dsr.deflated_sharpe_ratio(r, n_trials=10, var_trial_sr=1e-4)
    assert res.skew == pytest.approx(stats.skew(r))
    assert res.kurtosis == pytest.approx(stats.kurtosis(r, fisher=False))
    assert res.sr == pytest.approx(r.mean() / r.std(ddof=1))
    assert res.n_obs == 5000


def test_trial_stats_from_csv_converts_annualized_sharpe(tmp_path):
    path = tmp_path / "t.csv"
    _write_ledger(path, [("k", "a", "B", f"{{p:{s}}}", "s", "e", str(s)) for s in (1.0, 2.0, 3.0)])
    n, var = dsr.trial_stats(path, periods_per_year=100)
    assert n == 3
    assert var == pytest.approx(np.var([1.0, 2.0, 3.0], ddof=1) / 100)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        dsr.expected_max_sharpe(0, 0.1)
    with pytest.raises(ValueError):
        dsr.probabilistic_sharpe_ratio(0.1, 0.0, 1, 0.0, 3.0)
    with pytest.raises(ValueError):
        dsr.trial_stats(__import__("pathlib").Path("yok.csv"), 8760)


def test_passes_threshold_flag():
    assert not _paper(100).passes  # K-09: %95
    assert _paper(10).passes


def _write_ledger(path, rows):
    fields = ["kind", "strategy", "symbol", "params", "data_start", "data_end", "sharpe"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(dict(zip(fields, r, strict=True)))


def test_trial_stats_filters_and_dedupes(tmp_path):
    path = tmp_path / "t.csv"
    _write_ledger(
        path,
        [
            ("wf_train", "a", "BTC", "{p:1}", "s1", "e1", "1.0"),
            ("wf_train", "a", "BTC", "{p:2}", "s1", "e1", "2.0"),
            ("wf_train", "a", "BTC", "{p:2}", "s1", "e1", "2.0"),  # tekrar çalıştırma -> sayılmaz
            ("wf_train", "a", "ETH", "{p:1}", "s1", "e1", "9.0"),  # başka sembol
            ("wf_oos", "a", "BTC", "{}", "s2", "e2", "5.0"),  # başka tür
            ("wf_train", "b", "BTC", "{p:1}", "s1", "e1", "7.0"),  # başka strateji
        ],
    )
    n, var = dsr.trial_stats(path, 100, kinds={"wf_train"}, strategy="a", symbol="BTC")
    assert n == 2
    assert var == pytest.approx(np.var([1.0, 2.0], ddof=1) / 100)


def test_trial_stats_rejects_nan_sharpe(tmp_path):
    path = tmp_path / "t.csv"
    _write_ledger(
        path, [("k", "a", "B", "{}", "s", "e", "nan"), ("k", "a", "B", "{1}", "s", "e", "1")]
    )
    with pytest.raises(ValueError, match="Sharpe"):
        dsr.trial_stats(path, 100)


def test_dsr_rejects_non_finite_inputs():
    with pytest.raises(ValueError):
        dsr.deflated_sharpe_from_stats(
            sr=0.1, n_obs=100, skew=0.0, kurtosis=3.0, n_trials=10, var_trial_sr=float("nan")
        )


def test_trial_stats_requires_ledger_columns(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("sharpe\n1\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sütun"):
        dsr.trial_stats(path, 100)


def test_d8_daily_dsr_differs_from_hourly_on_same_series():
    """D-8: gün içinde tamamen otokorelasyonlu saatlik getiri (günün getirisi 24 saate eşit
    bölünmüş). Saatlik DSR gözlem sayısını 24 kat şişirip aşırı güvenli çıkar; günlük DSR
    gerçek bağımsız gözlem sayısını (gün) kullanır."""
    rng = np.random.default_rng(7)
    n_days = 400
    z = rng.standard_normal(n_days)
    day_r = 0.002 + 0.03 * (z - z.mean()) / z.std(ddof=1)  # gerçekleşen günlük SR tam 0.0667
    idx = pd.date_range("2022-01-01", periods=24 * n_days, freq="1h", tz="UTC")
    hourly = pd.Series(np.repeat((1 + day_r) ** (1 / 24) - 1, 24), index=idx)

    h = dsr.deflated_sharpe_ratio(hourly, n_trials=20, var_trial_sr=0.25 / (365.25 * 24))
    d = dsr.deflated_sharpe_daily(hourly, n_trials=20, var_trial_sr=0.25 / 365.25)

    assert d.n_obs == n_days
    assert h.n_obs == 24 * n_days
    assert d.dsr < h.dsr - 0.1  # saatlik versiyon belirgin biçimde iyimser
    np.testing.assert_allclose(d.sr, np.mean(day_r) / np.std(day_r, ddof=1), rtol=1e-2)


def test_trial_stats_accepts_fractional_periods_per_year(tmp_path):
    path = tmp_path / "t.csv"
    _write_ledger(path, [("k", "a", "B", f"{{p:{s}}}", "s", "e", str(s)) for s in (1.0, 3.0)])
    _, var = dsr.trial_stats(path, periods_per_year=365.25)
    assert var == pytest.approx(2.0 / 365.25)


def test_trial_stats_rerun_keeps_latest_value(tmp_path):
    """Aynı deneme yeniden koşulursa (ör. metrik tanımı değişti, D-8) EN SON değer sayılır."""
    path = tmp_path / "t.csv"
    _write_ledger(
        path,
        [
            ("k", "a", "B", "{p:1}", "s", "e", "9.0"),  # eski tanım
            ("k", "a", "B", "{p:2}", "s", "e", "2.0"),
            ("k", "a", "B", "{p:1}", "s", "e", "1.0"),  # yeniden koşu
        ],
    )
    n, var = dsr.trial_stats(path, 100)
    assert n == 2
    assert var == pytest.approx(np.var([1.0, 2.0], ddof=1) / 100)
