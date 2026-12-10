"""Parquet veri yükleyici + K-08 holdout kilidi + K-02 resample.

Holdout kilidi: varsayılan olarak HOLDOUT_START (2025-12-01) ve sonrası HİÇ döndürülmez
(holdout sonrası veriler dahil). Açmak için `unlock_holdout=True` ve `reason` zorunludur;
her açılış experiments/holdout_unlocks.csv'ye yazılır.
"""

from __future__ import annotations

import csv
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from kripto_lab import config

log = logging.getLogger(__name__)

KINDS = {"klines": "klines", "mark": "mark"}


def _root(data_dir: Path | None) -> Path:
    return Path(data_dir) if data_dir is not None else config.DATA_DIR


def kline_path(symbol: str, kind: str = "klines", data_dir: Path | None = None) -> Path:
    if kind not in KINDS:
        raise ValueError(f"bilinmeyen tür: {kind!r} (klines|mark)")
    return _root(data_dir) / KINDS[kind] / f"{symbol}_1h.parquet"


def daily_kline_path(symbol: str, data_dir: Path | None = None) -> Path:
    """G-14 evren hacmi için data.binance.vision günlük (1d) mumları."""
    return _root(data_dir) / "klines_1d" / f"{symbol}_1d.parquet"


def funding_path(symbol: str, data_dir: Path | None = None) -> Path:
    return _root(data_dir) / "funding" / f"{symbol}.parquet"


def metrics_path(symbol: str, data_dir: Path | None = None) -> Path:
    return _root(data_dir) / "metrics" / f"{symbol}.parquet"


def _audit_unlock(symbol: str, dataset: str, reason: str, audit_path: Path) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    new = not audit_path.exists()
    with audit_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp_utc", "symbol", "dataset", "reason"])
        w.writerow([datetime.now(UTC).isoformat(timespec="seconds"), symbol, dataset, reason])
    log.warning("HOLDOUT KİLİDİ AÇILDI: %s %s (%s)", symbol, dataset, reason)


def _read(
    path: Path,
    symbol: str,
    dataset: str,
    start: str | pd.Timestamp | None,
    end: str | pd.Timestamp | None,
    unlock_holdout: bool,
    reason: str | None,
    audit_path: Path | None,
) -> pd.DataFrame:
    if unlock_holdout and not (reason and reason.strip()):
        raise ValueError("holdout kilidini açmak için 'reason' zorunlu (K-08)")
    if not path.exists():
        raise FileNotFoundError(f"veri yok: {path} — önce scripts/download_data.py çalıştır")
    df = pd.read_parquet(path).sort_index()
    if unlock_holdout:
        _audit_unlock(symbol, dataset, reason or "", audit_path or config.HOLDOUT_AUDIT_PATH)
    else:
        df = df[df.index < config.HOLDOUT_START]
    if start is not None:
        df = df[df.index >= _utc(start)]
    if end is not None:
        df = df[df.index < _utc(end)]
    return df


def _utc(ts: str | pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def load_klines(
    symbol: str,
    kind: str = "klines",
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    data_dir: Path | None = None,
    unlock_holdout: bool = False,
    reason: str | None = None,
    audit_path: Path | None = None,
) -> pd.DataFrame:
    """1h mumlar. kind='klines' (last price) veya 'mark' (mark price). end hariç."""
    path = kline_path(symbol, kind, data_dir)
    return _read(path, symbol, kind, start, end, unlock_holdout, reason, audit_path)


def load_daily_klines(
    symbol: str,
    data_dir: Path | None = None,
    unlock_holdout: bool = False,
    reason: str | None = None,
    audit_path: Path | None = None,
) -> pd.DataFrame:
    """Günlük mumlar (indeks = günün açılışı). Holdout kilidi aynen geçerli (K-08)."""
    path = daily_kline_path(symbol, data_dir)
    return _read(path, symbol, "klines_1d", None, None, unlock_holdout, reason, audit_path)


def load_funding(
    symbol: str,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    data_dir: Path | None = None,
    unlock_holdout: bool = False,
    reason: str | None = None,
    audit_path: Path | None = None,
) -> pd.DataFrame:
    path = funding_path(symbol, data_dir)
    return _read(path, symbol, "funding", start, end, unlock_holdout, reason, audit_path)


def load_metrics(
    symbol: str,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    data_dir: Path | None = None,
    unlock_holdout: bool = False,
    reason: str | None = None,
    audit_path: Path | None = None,
) -> pd.DataFrame:
    path = metrics_path(symbol, data_dir)
    return _read(path, symbol, "metrics", start, end, unlock_holdout, reason, audit_path)


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """1h -> 4h/1D (K-02). Etiket = periyodun AÇILIŞ zamanı.

    Eksik saatli periyotlar (son periyot ve borsa kesintisi olanlar dahil) ATILIR ve
    sayısı uyarı olarak loglanır: kısmi veriden üretilmiş sahte mum yok.
    DİKKAT (lookahead): '1D' etiketli D satırının kapanışı D+1 00:00'da bilinir.
    """
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    out = df.resample(rule, label="left", closed="left").agg(agg)
    counts = df["close"].resample(rule, label="left", closed="left").count()
    expected = int(pd.Timedelta(rule) / pd.Timedelta("1h"))
    complete = counts >= expected
    partial = int(((counts > 0) & ~complete).sum())
    if partial:
        log.warning("resample %s: %d eksik saatli periyot atıldı", rule, partial)
    out = out[complete]
    return out.dropna(subset=["close"])
