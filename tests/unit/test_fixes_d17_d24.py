"""D-17..D-24 regresyon testleri (2026-12-05). Her test düzeltmeden ÖNCE yazıldı ve kırmızıydı."""

import csv
import logging

import numpy as np
import pandas as pd
import pytest

from kripto_lab import analysis, report
from kripto_lab.backtest import engine, metrics, trials
from kripto_lab.data import binance_vision as bv
from kripto_lab.data import fsutil, pipeline
from kripto_lab.data import funding as fd
from kripto_lab.strategies import trend
from kripto_lab.validation import pbo


def _daily(values, start="2021-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="1D", tz="UTC"))


# --- D-17: rejim etiketi önceki günün kapanışından --------------------------------------------


def test_d17_regime_label_uses_previous_close():
    rng = np.random.default_rng(1)
    close = _daily(100 * np.exp(np.cumsum(rng.normal(0.001, 0.03, 600))))
    reg = analysis.regimes(close)
    shocked = close.copy()
    shocked.iloc[400:] *= 100.0  # d=400 kapanışı sıçrıyor (SMA200 ~%50 artar)
    reg2 = analysis.regimes(shocked)
    # d günü etiketi d'nin kapanışını GÖRMEZ
    pd.testing.assert_series_equal(reg.iloc[:401], reg2.iloc[:401])


def test_d17_regime_is_unshifted_label_lagged_one_day():
    close = _daily(np.r_[np.linspace(100, 300, 260), np.linspace(300, 100, 260)])
    sma = close.rolling(200).mean()
    raw = analysis.classify(sma / sma.shift(20) - 1.0)
    pd.testing.assert_series_equal(analysis.regimes(close), raw.shift(1))


# --- D-18: funding filtresi NaN / eksik damga -------------------------------------------------


def _funding(days, rate=0.0001, start="2021-01-01"):
    idx = pd.date_range(start, periods=days * 3, freq="8h", tz="UTC", name="funding_time")
    return pd.DataFrame({"funding_rate": np.full(len(idx), rate)}, index=idx)


def test_d18_nan_funding_rate_raises_not_disables_filter():
    f = _funding(20)
    f.iloc[10, 0] = np.nan
    days = pd.date_range("2021-01-01", periods=20, freq="1D", tz="UTC")
    with pytest.raises(ValueError, match="NaN"):
        trend.funding_annualized_7d(f, days)


def test_d18_missing_stamps_in_window_raise():
    f = _funding(20)
    f = f.drop(f.index[30:33])  # gün 10'un 3 damgası eksik
    days = pd.date_range("2021-01-01", periods=20, freq="1D", tz="UTC")
    with pytest.raises(ValueError, match="eksik funding damgası"):
        trend.funding_annualized_7d(f, days)
    # eksik damga penceresi dışında kalan günler sorunsuz
    ok = trend.funding_annualized_7d(f, days[:9])
    assert ok.iloc[7:].notna().all()


def test_d18_missing_stamp_count_and_threshold():
    f = _funding(20).drop(pd.Timestamp("2021-01-11 08:00", tz="UTC"))  # tek damga eksik
    days = pd.date_range("2021-01-12", periods=3, freq="1D", tz="UTC")
    miss = trend.missing_funding_stamps(f, days)
    assert list(miss) == [1, 1, 1]
    ann = trend.funding_annualized_7d(f, days, max_missing=1)
    assert ann.notna().all()
    with pytest.raises(ValueError):
        trend.funding_annualized_7d(f, days, max_missing=0)


def test_d18_missing_stamps_at_window_end_are_counted():
    f = _funding(10)  # son damga 2021-01-10 16:00
    days = pd.date_range("2021-01-12", periods=1, freq="1D", tz="UTC")  # karar 01-13 00:00
    assert trend.missing_funding_stamps(f, days).iloc[0] >= 5


def test_d18_long_exposure_with_undefined_funding_raises():
    exposure = pd.Series([1.0, -1.0, np.nan])
    ann = pd.Series([np.nan, np.nan, np.nan])
    out = trend.funding_filter(exposure.iloc[1:], ann.iloc[1:])  # short / NaN maruziyet: sorun yok
    assert out.iloc[0] == -1.0
    with pytest.raises(ValueError, match="funding"):
        trend.funding_filter(exposure, ann)


# --- D-19: Sharpe NaN hatası, Sortino/Calmar +inf, raporda NaN/∞ ayrı --------------------------


def test_d19_sharpe_of_nan_raises():
    with pytest.raises(ValueError, match="NaN"):
        metrics.sharpe_of(np.array([0.01, np.nan, 0.02]), 365.25)


def _eq(values, start="2021-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="1h", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def test_d19_no_loss_days_sortino_and_no_drawdown_calmar_are_inf():
    eq = _eq(np.linspace(1.0, 1.5, 24 * 60))  # monoton artan: zarar günü yok, düşüş yok
    m = metrics.compute(eq)
    assert m["sortino"] == np.inf
    assert m["calmar"] == np.inf


def test_d19_flat_equity_stays_zero():
    m = metrics.compute(_eq([1.0] * 100))
    assert m["sortino"] == 0.0 and m["calmar"] == 0.0


def test_d19_report_cell_distinguishes_nan_and_inf():
    assert report.fmt_cell(float("nan"), "{:.2f}") == "NaN"
    assert report.fmt_cell(float("inf"), "{:.2f}") == "∞"
    assert report.fmt_cell(float("-inf"), "{:.2f}") == "−∞"
    assert report.fmt_cell(None, "{:.2f}") == "—"
    assert report.fmt_cell(1.234, "{:.2f}") == "1.23"


# --- D-20: deftere iflas sütunu, eski başlık taşınır ------------------------------------------


def _rec(**kw):
    base = dict(
        kind="backtest",
        strategy="s",
        symbol="BTCUSDT",
        params={},
        data_start="2020-01-01",
        data_end="2020-02-01",
        n_bars=10,
        leverage=1.0,
        sharpe=1.0,
        max_drawdown=-0.1,
        n_trades=3,
        total_return=0.2,
        cagr=0.1,
        calmar=1.0,
        bankrupt=False,
    )
    base.update(kw)
    return base


def test_d20_ledger_has_bankrupt_column(tmp_path):
    path = tmp_path / "t.csv"
    trials.append_trial(_rec(bankrupt=True), path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert "bankrupt" in trials.FIELDS
    assert rows[0]["bankrupt"] == "True"


def test_d20_legacy_header_migrated_and_rows_kept(tmp_path):
    path = tmp_path / "t.csv"
    legacy = trials.LEGACY_FIELDS
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(legacy)
        w.writerow([f"v{i}" for i in range(len(legacy))])
    with pytest.raises(ValueError, match="migrate"):
        trials.append_trial(_rec(), path)
    assert trials.migrate_ledger(path) == 1
    assert trials.migrate_ledger(path) == 0  # idempotent
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(rows[0]) == trials.FIELDS
    assert rows[0]["sharpe"] == f"v{legacy.index('sharpe')}"
    assert rows[0]["bankrupt"] == ""  # eski satır: bilinmiyor
    trials.append_trial(_rec(), path)
    assert trials.count_trials(path) == 2


def test_d20_run_backtest_logs_bankrupt(tmp_path):
    idx = pd.date_range("2021-01-01", periods=10, freq="1h", tz="UTC")
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=idx)
    cfg = engine.BacktestConfig(
        symbol="T", strategy="s", allow_no_funding=True, trials_path=tmp_path / "t.csv"
    )
    engine.run_backtest(bars, bars, pd.Series(0.0, index=idx), cfg)
    rows = list(csv.DictReader((tmp_path / "t.csv").open(encoding="utf-8")))
    assert rows[0]["bankrupt"] == "False"


# --- D-21: indirme / dosya tarafı -------------------------------------------------------------


class _Closable:
    def __init__(self, fail=False):
        self.fail, self.closed = fail, False

    def close(self):
        self.closed = True
        if self.fail:
            raise OSError("kapanmadı")


def test_d21_close_all_closes_remaining_sessions_when_one_fails():
    made = [_Closable(), _Closable(fail=True), _Closable()]
    it = iter(made)
    ts = pipeline.ThreadSessions(lambda: next(it))
    for s in made:
        ts._made.append(s)
    with pytest.raises(OSError):
        ts.close_all()
    assert all(s.closed for s in made)


def test_d21_close_error_does_not_mask_original_exception(caplog):
    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(KeyError, match="asıl"),
        pipeline.per_thread(lambda: _Closable(fail=True)) as session,
    ):
        session()
        raise KeyError("asıl hata")
    assert "kapat" in caplog.text


def test_d21_temp_unlink_failure_other_than_missing_is_logged(tmp_path, monkeypatch, caplog):
    def bad_write(tmp):
        tmp.write_bytes(b"x")
        raise RuntimeError("yazım hatası")

    def bad_unlink(self, missing_ok=False):
        raise PermissionError("kilitli")

    monkeypatch.setattr(type(tmp_path), "unlink", bad_unlink)
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="yazım"):
        fsutil._atomic(tmp_path / "f.bin", bad_write)
    assert "kilitli" in caplog.text


class _InfoSession:
    def __init__(self, payload):
        self.payload = payload

    def get(self, url, params=None, timeout=None):
        class R:
            status_code, headers = 200, {}

            def json(_):
                return self.payload

            def raise_for_status(_):
                pass

        return R()

    def close(self):
        pass


def test_d21_empty_funding_info_does_not_overwrite_cache(tmp_path):
    good = [{"symbol": "X", "fundingIntervalHours": 4, "updateTime": 0}]
    pipeline.download_funding_info(lambda: _InfoSession(good), tmp_path)
    cache = tmp_path / "funding" / "funding_info.parquet"
    before = cache.read_bytes()
    with pytest.raises(ValueError, match="boş"):
        pipeline.download_funding_info(lambda: _InfoSession([]), tmp_path)
    assert cache.read_bytes() == before


def test_d21_empty_funding_history_has_clear_error():
    with pytest.raises(ValueError, match="boş"):
        fd.normalize_funding([])


# --- D-22: tip ve tasarım ---------------------------------------------------------------------


def test_d22_fetch_stats_lock_not_an_init_field():
    with pytest.raises(TypeError):
        bv.FetchStats(_lock=None)
    with pytest.raises(ValueError):
        bv.FetchStats().add("bilinmeyen", "k")


def test_d22_run_backtest_takes_config_object():
    idx = pd.date_range("2021-01-01", periods=5, freq="1h", tz="UTC")
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=idx)
    pos = pd.Series(0.0, index=idx)
    with pytest.raises(TypeError):
        engine.run_backtest(bars, bars, pos, symbol="T", strategy="s")  # eski stil
    cfg = engine.BacktestConfig(symbol="T", strategy="s", allow_no_funding=True, log_trial=False)
    rep = engine.run_backtest(bars, bars, pos, cfg)
    assert rep.metrics["n_trades"] == 0
    with pytest.raises(AttributeError):
        cfg.symbol = "X"  # frozen
    with pytest.raises(ValueError):
        engine.BacktestConfig(symbol="", strategy="s")


def test_d22_pipeline_reports_are_typed():
    for name in ("FrameReport", "KlineReport", "MetricsReport", "FundingReport"):
        assert hasattr(pipeline, name)
    assert "redownloaded" in pipeline.KlineReport.__annotations__


def test_d22_spec_param_accessor():
    assert trend.Spec("A", False, 30).lookback == 30
    with pytest.raises(ValueError):
        _ = trend.Spec("C").lookback


# --- D-23: portföy ortalama kaldıracı ağırlıklı -----------------------------------------------


def test_d23_portfolio_gross_exposure_is_equity_weighted():
    idx = pd.date_range("2021-01-01", periods=2, freq="1h", tz="UTC")
    eq = [pd.Series([3.0, 1.0], index=idx), pd.Series([1.0, 1.0], index=idx)]
    ex = [pd.Series([1.0, 2.0], index=idx), pd.Series([3.0, 0.0], index=idx)]
    gross = analysis.portfolio_gross_exposure(eq, ex)
    np.testing.assert_allclose(gross.to_numpy(), [(3 * 1 + 1 * 3) / 4, (1 * 2 + 0) / 2])


def test_d23_weighted_leverage_differs_from_plain_mean():
    idx = pd.date_range("2021-01-01", periods=1, freq="1h", tz="UTC")
    eq = [pd.Series([9.0], index=idx), pd.Series([1.0], index=idx)]
    ex = [pd.Series([1.0], index=idx), pd.Series([3.0], index=idx)]
    assert analysis.portfolio_gross_exposure(eq, ex).iloc[0] == pytest.approx(1.2)


# --- D-24: PBO eşitlikte sütun sırasından bağımsız --------------------------------------------


def _tie_matrix():
    rng = np.random.default_rng(7)
    t, s = 320, 16
    blk = t // s
    a = np.zeros(t)
    a[:blk] = rng.normal(0.01, 0.01, blk)  # yalnızca blok 0'da işlem, OOS'ta iyi
    b = np.zeros(t)
    b[-blk:] = rng.normal(-0.01, 0.01, blk)  # yalnızca blok 15'te işlem, OOS'ta kötü
    losers = -0.01 + rng.normal(0, 0.002, (t, 3))  # her yerde negatif Sharpe
    return pd.DataFrame(np.column_stack([a, b, losers]), columns=["A", "B", "L1", "L2", "L3"])


def test_d24_pbo_invariant_to_column_order_with_is_ties():
    m = _tie_matrix()
    r1 = pbo.pbo_cscv(m, 16)
    r2 = pbo.pbo_cscv(m[m.columns[::-1]], 16)
    rng = np.random.default_rng(0)
    r3 = pbo.pbo_cscv(m[list(rng.permutation(m.columns))], 16)
    assert r1.pbo == r2.pbo == r3.pbo
    np.testing.assert_allclose(r1.logits, r2.logits)
    np.testing.assert_allclose(r1.logits, r3.logits)
    assert r1.prob_oos_loss == r2.prob_oos_loss


def test_d24_relative_rank_logit_averages_tied_best():
    lam = pbo.relative_rank_logit(np.array([1.0, 1.0, 0.0]), np.array([3.0, 1.0, 2.0]))
    # bağlı en iyiler: sıra 3 ve 1 -> ortalama ω = 2/4 -> λ = 0
    assert lam == pytest.approx(0.0)


# --- D-21 ek: _safe_local_path dosya yolunu resolve ETMEZ (Windows yarış durumu) ---------------


def test_d21_safe_local_path_does_not_resolve_file_path(tmp_path, monkeypatch):
    """Paralel indirmede Path.resolve() yazılmakta olan dosyada anlık farklı yol dönebiliyordu
    (aralıklı 'güvensiz anahtar' hatası). Denetim sözcüksel olmalı: yalnızca kök çözülür."""
    root = tmp_path.resolve()
    real_resolve = type(tmp_path).resolve

    def flaky_resolve(self, strict=False):
        if self in (root, tmp_path):
            return real_resolve(self, strict)
        return type(tmp_path)("C:/baska/yer")  # yarışta dönen yanlış yolu taklit et

    monkeypatch.setattr(type(tmp_path), "resolve", flaky_resolve)
    key = "data/futures/um/monthly/klines/X/1h/X-1h-2020-01.zip"
    local = bv._safe_local_path(tmp_path, key)
    assert local == root / key
    with pytest.raises(ValueError):
        bv._safe_local_path(tmp_path, "data/../../dis.zip")


def test_d18_missing_single_stamp_of_4h_symbol_is_counted():
    """HIGH (silent-failure): 4 saatlik sembolde tek eksik damga 8 saatlik boşluk yaratır; sabit
    8 saat kuralı bunu görmüyordu. Komşu aralıklardan uzun boşluk = eksik damga."""
    idx = pd.date_range("2021-01-01", periods=6 * 20, freq="4h", tz="UTC")
    f = pd.DataFrame({"funding_rate": 0.0001}, index=idx).drop(idx[60])
    days = pd.date_range("2021-01-12", periods=3, freq="1D", tz="UTC")
    assert (trend.missing_funding_stamps(f, days) == 1).all()
