import pandas as pd
import pytest

from kripto_lab import config
from kripto_lab.data import loader


def _write_klines(data_dir, kind="klines", start="2025-11-30", periods=72):
    idx = pd.date_range(start, periods=periods, freq="1h", tz="UTC", name="open_time")
    df = pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1.0}, index=idx
    )
    path = loader.kline_path("BTCUSDT", kind, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def test_holdout_locked_by_default(tmp_path):
    _write_klines(tmp_path)
    df = loader.load_klines("BTCUSDT", data_dir=tmp_path)
    assert df.index.max() < config.HOLDOUT_START
    assert len(df) == 24  # yalnızca 2025-11-30


def test_holdout_lock_also_hides_data_after_holdout(tmp_path):
    _write_klines(tmp_path, start="2026-11-30", periods=72)
    assert loader.load_klines("BTCUSDT", data_dir=tmp_path).empty


def test_end_argument_cannot_bypass_lock(tmp_path):
    _write_klines(tmp_path)
    df = loader.load_klines("BTCUSDT", end="2030-01-01", data_dir=tmp_path)
    assert df.index.max() < config.HOLDOUT_START


def test_unlock_requires_reason(tmp_path):
    _write_klines(tmp_path)
    with pytest.raises(ValueError):
        loader.load_klines("BTCUSDT", data_dir=tmp_path, unlock_holdout=True)


def test_unlock_returns_holdout_and_writes_audit(tmp_path):
    _write_klines(tmp_path)
    audit = tmp_path / "audit.csv"
    df = loader.load_klines(
        "BTCUSDT",
        data_dir=tmp_path,
        unlock_holdout=True,
        reason="final test",
        audit_path=audit,
    )
    assert df.index.max() >= config.HOLDOUT_START
    text = audit.read_text(encoding="utf-8")
    assert "final test" in text and "BTCUSDT" in text


def test_mark_kind_and_start_filter(tmp_path):
    _write_klines(tmp_path, kind="mark")
    df = loader.load_klines("BTCUSDT", kind="mark", start="2025-11-30 12:00", data_dir=tmp_path)
    assert df.index.min() == pd.Timestamp("2025-11-30 12:00", tz="UTC")
    assert len(df) == 12


def test_unknown_kind_rejected(tmp_path):
    with pytest.raises(ValueError):
        loader.load_klines("BTCUSDT", kind="spot", data_dir=tmp_path)


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        loader.load_klines("BTCUSDT", data_dir=tmp_path)


def test_funding_holdout_lock(tmp_path):
    idx = pd.date_range("2025-11-30", periods=6, freq="8h", tz="UTC", name="funding_time")
    df = pd.DataFrame(
        {"funding_rate": 0.0001, "offset_ms": 0, "mark_price": float("nan")}, index=idx
    )
    path = loader.funding_path("BTCUSDT", tmp_path)
    path.parent.mkdir(parents=True)
    df.to_parquet(path)
    out = loader.load_funding("BTCUSDT", data_dir=tmp_path)
    assert len(out) == 3
    assert out.index.max() < config.HOLDOUT_START


def test_resample_ohlcv_4h_and_daily():
    idx = pd.date_range("2020-01-01", periods=48, freq="1h", tz="UTC", name="open_time")
    close = pd.Series(range(48), index=idx, dtype=float)
    df = pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close + 0.5, "volume": 1.0}
    )
    r4 = loader.resample_ohlcv(df, "4h")
    assert len(r4) == 12
    first = r4.iloc[0]
    assert (first["open"], first["high"], first["low"], first["close"], first["volume"]) == (
        0.0,
        4.0,
        -1.0,
        3.5,
        4.0,
    )
    d = loader.resample_ohlcv(df, "1D")
    assert len(d) == 2
    assert d.index[0] == pd.Timestamp("2020-01-01", tz="UTC")
    assert d.iloc[0]["close"] == 23.5


def test_resample_drops_incomplete_last_period():
    idx = pd.date_range("2020-01-01", periods=30, freq="1h", tz="UTC", name="open_time")
    df = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx
    )
    assert len(loader.resample_ohlcv(df, "1D")) == 1


def test_resample_drops_incomplete_middle_periods():
    idx = pd.date_range("2020-01-01", periods=72, freq="1h", tz="UTC", name="open_time")
    idx = idx.delete(30)  # 2. günde 1 saat eksik
    df = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx
    )
    out = loader.resample_ohlcv(df, "1D")
    assert list(out.index.day) == [1, 3]
