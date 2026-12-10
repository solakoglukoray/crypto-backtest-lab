"""Binance USDT-M funding geçmişi (/fapi/v1/fundingRate) ve güncel aralık (/fapi/v1/fundingInfo).

K-12: funding aralığı sabit değildir; hiçbir yerde 8 saat varsayılmaz.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from kripto_lab.data.http import get_with_retry

FAPI = "https://fapi.binance.com"
FUNDING_RATE_URL = f"{FAPI}/fapi/v1/fundingRate"
FUNDING_INFO_URL = f"{FAPI}/fapi/v1/fundingInfo"
PAGE_LIMIT = 1000
HOUR_MS = 3_600_000


def fetch_funding_history(
    symbol: str,
    start_ms: int,
    end_ms: int,
    session: Any,
    limit: int = PAGE_LIMIT,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """startTime'ı son kaydın +1 ms'si yaparak sayfalar; sayfa boş/eksik gelince durur."""
    rows: list[dict] = []
    cursor = start_ms
    while cursor <= end_ms:
        params = {"symbol": symbol, "startTime": cursor, "endTime": end_ms, "limit": limit}
        page = get_with_retry(session, FUNDING_RATE_URL, params=params, sleep=sleep).json()
        if not isinstance(page, list):
            raise ValueError(f"beklenmeyen fundingRate cevabı: {page!r}")
        if not page:
            break
        rows.extend(page)
        cursor = int(page[-1]["fundingTime"]) + 1
        if len(page) < limit:
            break
        sleep(0.2)  # ağırlık limitine saygı
    return rows


def fetch_funding_info(session: Any) -> pd.DataFrame:
    """Yalnızca ayarlanmış (varsayılandan farklı) semboller döner; listede olmayan = varsayılan.

    D-13: yanıt tipi doğrulanır (liste, her öğe dict, `symbol` str, `fundingIntervalHours`
    pozitif tamsayı). `updateTime` ms damgasıdır; bazı satırlarda (disclaimer=True) hiç yoktur:
    bu satırlarda NaT kalır ve `has_update_time=False` ile AÇIKÇA işaretlenir. Var olup sayı
    olmayan değer hata verir.
    """
    data = get_with_retry(session, FUNDING_INFO_URL).json()
    if not isinstance(data, list):
        raise ValueError(f"beklenmeyen fundingInfo cevabı (liste değil): {data!r:.200}")
    for i, row in enumerate(data):
        _validate_info_row(i, row)
    df = pd.DataFrame(data)
    if df.empty:
        return df
    df["fundingIntervalHours"] = df["fundingIntervalHours"].astype("int64")
    raw_ut = df["updateTime"] if "updateTime" in df else pd.Series(np.nan, index=df.index)
    df["has_update_time"] = raw_ut.notna()
    df["updateTime"] = pd.to_datetime(raw_ut.astype("Float64"), unit="ms", utc=True)
    return df


def _validate_info_row(i: int, row: Any) -> None:
    if not isinstance(row, dict):
        raise ValueError(f"fundingInfo[{i}] dict değil: {row!r}")
    if not isinstance(row.get("symbol"), str) or not row["symbol"]:
        raise ValueError(f"fundingInfo[{i}] geçersiz symbol: {row!r}")
    hours = row.get("fundingIntervalHours")
    if isinstance(hours, bool) or not isinstance(hours, int) or hours <= 0:
        raise ValueError(f"fundingInfo[{i}] geçersiz fundingIntervalHours: {row!r}")
    ut = row.get("updateTime")
    if ut is not None and (isinstance(ut, bool) or not isinstance(ut, int | float)):
        raise ValueError(f"fundingInfo[{i}] geçersiz updateTime: {row!r}")


def normalize_funding(raw: list[dict], symbol: str = "?") -> pd.DataFrame:
    """Damgaları en yakın tam saate yuvarlar; ham sapmayı `offset_ms` olarak saklar.
    D-21: boş veri anlaşılır hata verir (KeyError değil)."""
    if not raw:
        raise ValueError(f"{symbol}: funding verisi boş (API/dosya hiç kayıt döndürmedi)")
    df = pd.DataFrame(raw)
    t = df["fundingTime"].astype("int64")
    rounded = ((t + HOUR_MS // 2) // HOUR_MS) * HOUR_MS
    out = pd.DataFrame(
        {
            "funding_rate": df["fundingRate"].astype("float64"),
            "mark_price": pd.to_numeric(df.get("markPrice", pd.Series(dtype=str)), errors="coerce"),
            "offset_ms": (t - rounded).astype("int64"),
        }
    )
    out.index = pd.DatetimeIndex(pd.to_datetime(rounded, unit="ms", utc=True)).as_unit("ns")
    out.index.name = "funding_time"
    out = out[~out.index.duplicated(keep="first")]
    return out.sort_index()


def funding_intervals_hours(df: pd.DataFrame) -> pd.Series:
    """Ardışık damgalar arası süre (saat); indeks = aralığın bittiği damga."""
    diffs = df.index.to_series().diff().dropna()
    return (diffs.dt.total_seconds() / 3600.0).rename("interval_h")


def interval_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Aralığın değiştiği noktalar: ilk satır başlangıç aralığı, sonrakiler geçişler."""
    iv = funding_intervals_hours(df)
    changed = iv.ne(iv.shift())
    return iv[changed].to_frame()


MAX_INTERVAL_H = 8.0  # K-12: bilinen en uzun funding aralığı


def missing_per_gap(stamps: pd.DatetimeIndex, max_interval_h: float = MAX_INTERVAL_H) -> np.ndarray:
    """Her damgaya biten boşlukta eksik damga sayısı (ilk eleman 0).

    İki kural, büyüğü alınır:
      * mutlak: g saatlik boşlukta ceil(g / 8) − 1 (8 saatten uzun aralık yoktur, K-12);
      * yerel: boşluk HER İKİ komşu aralıktan uzunsa (ör. 4 saatlik sembolde 4, 8, 4) eksik
        damga: round(g / max(önceki, sonraki)) − 1. Aralık değişimi (4, 4, 8, 8) eksik sayılmaz,
        çünkü yeni aralık bir sonraki boşlukta da sürer.
    """
    n = len(stamps)
    out = np.zeros(n, dtype=int)
    if n < 2:
        return out
    g = np.asarray((stamps[1:] - stamps[:-1]) / pd.Timedelta(hours=1), dtype=float)
    absolute = np.maximum(np.ceil(g / max_interval_h - 1e-9) - 1, 0)
    prev = np.r_[np.inf, g[:-1]]
    nxt = np.r_[g[1:], np.inf]
    ref = np.minimum(
        np.maximum(np.where(np.isinf(prev), nxt, prev), np.where(np.isinf(nxt), prev, nxt)),
        max_interval_h,
    )
    longer = (g > prev * 1.5) & (g > nxt * 1.5)
    local = np.where(longer & np.isfinite(ref), np.maximum(np.round(g / ref) - 1, 0), 0)
    out[1:] = np.maximum(absolute, local).astype(int)
    return out


def tail_missing(
    stamps: pd.DatetimeIndex, at: pd.DatetimeIndex, max_interval_h: float = MAX_INTERVAL_H
) -> np.ndarray:
    """Son damgadan `at` anlarına kadar eksik damga sayısı; beklenen aralık = son aralık (≤ 8h)."""
    if len(stamps) == 0:
        return np.full(len(at), np.iinfo(np.int32).max)
    last = (
        float((stamps[-1] - stamps[-2]) / pd.Timedelta(hours=1))
        if len(stamps) > 1
        else max_interval_h
    )
    step = min(last, max_interval_h)
    g = np.asarray((at - stamps[-1]) / pd.Timedelta(hours=1), dtype=float)
    return np.maximum(np.ceil(g / step - 1e-9) - 1, 0).astype(int)
