"""G-01 veri hattı: indir -> ayrıştır -> birleştir -> parquet (UTC)."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd

from kripto_lab import config
from kripto_lab.data import binance_vision as bv
from kripto_lab.data import funding as fd
from kripto_lab.data import loader
from kripto_lab.data.fsutil import atomic_save_parquet

log = logging.getLogger(__name__)

PARSERS: dict[str, Callable[[bytes], pd.DataFrame]] = {
    "kline": bv.parse_kline_csv,
    "metrics": bv.parse_metrics_csv,
}
VISION_KIND = {"klines": "klines", "mark": "markPriceKlines"}
MAX_WORKERS = 8


class FrameReport(TypedDict):
    files: int
    rows: int
    duplicates_dropped: int
    conflicting_duplicates: int


class KlineReport(FrameReport):
    filled_from_daily: list[str]
    missing_hours: int
    start: pd.Timestamp
    end: pd.Timestamp
    downloaded: int
    from_cache: int
    redownloaded: list[str]


class MetricsReport(TypedDict, total=False):
    files: int
    rows: int
    duplicates_dropped: int
    conflicting_duplicates: int
    note: str
    start: pd.Timestamp
    end: pd.Timestamp
    downloaded: int
    from_cache: int
    redownloaded: list[str]


class FundingReport(TypedDict):
    rows: int
    start: pd.Timestamp
    end: pd.Timestamp
    max_abs_offset_ms: int
    vision_rows: int


def build_frame(
    keys: Iterable[str], fetch: Callable[[str], bytes], kind: str, workers: int = 1
) -> tuple[pd.DataFrame, FrameReport]:
    """Dosyaları çekip ayrıştırır, birleştirir, sıralar; tekrar eden damgaları atar ve sayar."""
    keys = list(keys)
    if not keys:
        raise ValueError("işlenecek dosya yok (liste boş)")
    parse = PARSERS[kind]

    def _one(key: str) -> pd.DataFrame:
        return parse(_maybe_unzip(fetch(key)))

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            frames = list(ex.map(_one, keys))
    else:
        frames = [_one(k) for k in keys]
    df = pd.concat(frames).sort_index(kind="stable")
    return _dedup(df, files=len(keys))


def _dedup(df: pd.DataFrame, files: int) -> tuple[pd.DataFrame, FrameReport]:
    """Tekrar eden damgalarda İLK geleni (anahtar sırası: aylık önce) tutar; değeri farklı
    olan çakışmaları sayar ve uyarır (sessiz atma yok)."""
    dup_any = df.index.duplicated(keep=False)
    conflicts = 0
    if dup_any.any():
        groups = df[dup_any].groupby(level=0)
        conflicts = int((groups.nunique(dropna=False) > 1).any(axis=1).sum())
        if conflicts:
            log.warning("%d damgada farklı değerli tekrar var; ilk gelen tutuldu", conflicts)
    dup = df.index.duplicated(keep="first")
    report: FrameReport = {
        "files": files,
        "rows": int(len(df) - dup.sum()),
        "duplicates_dropped": int(dup.sum()),
        "conflicting_duplicates": conflicts,
    }
    return df[~dup], report


def _maybe_unzip(data: bytes) -> bytes:
    return bv.read_zip_member(data) if data[:2] == b"PK" else data


def build_funding_frame(raw: list[dict], symbol: str = "?") -> pd.DataFrame:
    return fd.normalize_funding(raw, symbol)


def _save(df: pd.DataFrame, path: Path) -> None:
    atomic_save_parquet(df, path)  # D-10: benzersiz geçici ad


def _missing_index(df: pd.DataFrame, start: pd.Timestamp) -> pd.DatetimeIndex:
    expected = pd.date_range(start, df.index.max(), freq="1h", tz="UTC")
    return expected.difference(df.index)


def _missing_days(df: pd.DataFrame, start: pd.Timestamp) -> list[str]:
    return sorted({f"{t:%Y-%m-%d}" for t in _missing_index(df, start)})


def _missing_hours(df: pd.DataFrame, start: pd.Timestamp) -> int:
    n = len(_missing_index(df, start))
    if n:
        log.warning("doldurma sonrası %d saat eksik kaldı (bkz. test_no_unexpected_gaps)", n)
    return n


SessionFactory = Callable[[], Any]


class ThreadSessions:
    """Her iş parçacığına kendi oturumunu verir (D-6: Session paylaşılmaz); `close_all` ile
    oluşturulan TÜM oturumlar kapatılır (D-10)."""

    def __init__(self, factory: SessionFactory) -> None:
        self._factory = factory
        self._local = threading.local()
        self._made: list[Any] = []
        self._lock = threading.Lock()

    def __call__(self) -> Any:
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._factory()
            self._local.session = s
            with self._lock:
                self._made.append(s)
        return s

    def close_all(self) -> None:
        """TÜM oturumları kapatmayı dener (D-21): biri hata verse de kalanlar kapanır; her hata
        loglanır, sonra ilk hata yükseltilir."""
        with self._lock:
            made, self._made = self._made, []
        errors: list[Exception] = []
        for s in made:
            close = getattr(s, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except Exception as exc:
                log.error("HTTP oturumu kapatılamadı: %r", exc)
                errors.append(exc)
        if errors:
            raise errors[0]


@contextlib.contextmanager
def per_thread(factory: SessionFactory) -> Iterator[ThreadSessions]:
    """Gövde hata verirse kapatma hatası asıl hatayı ÖRTMEZ (loglanır); gövde başarılıysa
    kapatma hatası yükseltilir (D-21)."""
    sessions = ThreadSessions(factory)
    try:
        yield sessions
    except BaseException:
        try:
            sessions.close_all()
        except Exception:
            log.exception("oturum kapatma hatası (asıl hata aşağıda yükseltiliyor)")
        raise
    sessions.close_all()


def download_klines(
    symbol: str, kind: str, session_factory: SessionFactory, data_dir: Path
) -> KlineReport:
    """Aylık dosyalar + aylık dosyası olmayan aylar için günlükler; ardından aylık dosyanın
    içinde eksik kalan günler varsa (gerçek vaka: markPriceKlines) günlük dosyadan doldurulur."""
    with per_thread(session_factory) as session:
        return _download_klines(symbol, kind, session, data_dir)


def _download_klines(
    symbol: str, kind: str, session: ThreadSessions, data_dir: Path
) -> KlineReport:
    monthly_p, daily_p = bv.kline_prefixes(symbol, VISION_KIND[kind])
    daily = bv.list_keys(daily_p, session())
    keys = bv.plan_files(bv.list_keys(monthly_p, session()), daily, config.HISTORY_START)
    if not keys:
        raise ValueError(f"{symbol} {kind}: data.binance.vision'da dosya bulunamadı")
    raw_dir = data_dir / "raw"
    stats = bv.FetchStats()

    def fetch(k: str) -> bytes:
        return bv.fetch_file(k, raw_dir, session(), stats)

    df, report = build_frame(keys, fetch, kind="kline", workers=MAX_WORKERS)
    df = df[df.index >= config.HISTORY_START]

    by_day = {_day_of(k): k for k in daily}
    fill_keys = [by_day[d] for d in _missing_days(df, config.HISTORY_START) if d in by_day]
    fill_keys = [k for k in fill_keys if k not in keys]
    if fill_keys:
        extra, _ = build_frame(fill_keys, fetch, kind="kline", workers=MAX_WORKERS)
        df, fill_report = _dedup(pd.concat([df, extra]).sort_index(kind="stable"), files=0)
        report["conflicting_duplicates"] += fill_report["conflicting_duplicates"]
        log.info("%s %s: %d gün günlük dosyadan dolduruldu", symbol, kind, len(fill_keys))
    _save(df, loader.kline_path(symbol, kind, data_dir))
    snap = _fetch_report(stats)
    return {
        "files": report["files"],
        "rows": len(df),
        "duplicates_dropped": report["duplicates_dropped"],
        "conflicting_duplicates": report["conflicting_duplicates"],
        "filled_from_daily": [_day_of(k) for k in fill_keys],
        "missing_hours": _missing_hours(df, config.HISTORY_START),
        "start": df.index.min(),
        "end": df.index.max(),
        "downloaded": snap["downloaded"],
        "from_cache": snap["from_cache"],
        "redownloaded": snap["redownloaded"],
    }


def _fetch_report(stats: bv.FetchStats) -> bv.FetchCounts:
    snap = stats.snapshot()
    if snap["redownloaded"]:
        log.warning("%d önbellek dosyası bozuktu, yeniden indirildi", len(snap["redownloaded"]))
    return snap


def _day_of(key: str) -> str:
    return key.rsplit("-1h-", 1)[-1].removesuffix(".zip")


DAILY_HISTORY_START = pd.Timestamp("2019-01-01", tz="UTC")  # 2020 başı seçimleri için yaş/hacim


class DailyReport(TypedDict, total=False):
    files: int
    rows: int
    duplicates_dropped: int
    conflicting_duplicates: int
    note: str
    start: pd.Timestamp
    end: pd.Timestamp
    downloaded: int
    from_cache: int
    redownloaded: list[str]


def download_daily_klines(
    symbol: str, session_factory: SessionFactory, data_dir: Path
) -> DailyReport:
    """G-14 evren seçimi için günlük (1d) mumlar: holdout başlangıcından (K-08) ÖNCEKİ aylar.
    Holdout aylarının dosyaları İNDİRİLMEZ. Aylık dosyası olmayan aylar günlük dosyayla."""
    holdout_month = f"{config.HOLDOUT_START:%Y-%m}"
    with per_thread(session_factory) as session:
        monthly_p, daily_p = bv.kline_prefixes(symbol, "klines", interval="1d")
        monthly = bv.list_keys(monthly_p, session())
        daily = bv.list_keys(daily_p, session())  # aylık dosyası olmayan aylar (delist ayı)
        keys = [
            k
            for k in bv.plan_files(monthly, daily, DAILY_HISTORY_START)
            if (bv.month_of(k) or "9999") < holdout_month
        ]
        if not keys:
            return {"files": 0, "note": "günlük mum dosyası yok (holdout öncesi)"}
        raw_dir = data_dir / "raw"
        stats = bv.FetchStats()
        df, report = build_frame(
            keys,
            lambda k: bv.fetch_file(k, raw_dir, session(), stats),
            kind="kline",
            workers=1,
        )
    df = df[df.index < config.HOLDOUT_START]
    _save(df, loader.daily_kline_path(symbol, data_dir))
    out: DailyReport = {**report, "start": df.index.min(), "end": df.index.max()}
    out.update(_fetch_report(stats))
    return out


def download_metrics(symbol: str, session_factory: SessionFactory, data_dir: Path) -> MetricsReport:
    with per_thread(session_factory) as session:
        keys = bv.list_keys(bv.metrics_prefix(symbol), session())
        if not keys:
            return {"files": 0, "note": "metrics verisi yok"}
        raw_dir = data_dir / "raw"
        stats = bv.FetchStats()
        df, report = build_frame(
            keys,
            lambda k: bv.fetch_file(k, raw_dir, session(), stats),
            kind="metrics",
            workers=MAX_WORKERS,
        )
    _save(df, loader.metrics_path(symbol, data_dir))
    out: MetricsReport = {**report, "start": df.index.min(), "end": df.index.max()}
    out.update(_fetch_report(stats))
    return out


def download_funding(symbol: str, session_factory: SessionFactory, data_dir: Path) -> FundingReport:
    """API funding geçmişi; API'nin ilk damgasından önceki aylar (ticker yeniden kullanılınca API
    eski geçmişi vermiyor, ör. LITUSDT) data.binance.vision aylık fundingRate dosyalarından
    (SHA256) alınır. Çakışan damgalarda iki kaynak uyuşmalı; aksi HATA. API öncelikli."""
    start_ms = int(config.HISTORY_START.timestamp() * 1000)
    end_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    with per_thread(session_factory) as session:
        raw = fd.fetch_funding_history(symbol, start_ms, end_ms, session=session())
        api = build_funding_frame(raw, symbol) if raw else None
        first = api.index.min() if api is not None else config.HOLDOUT_START
        vision = _vision_funding_before(symbol, first, session, data_dir)
    df = _merge_funding(symbol, api, vision)
    _save(df, loader.funding_path(symbol, data_dir))
    return {
        "rows": len(df),
        "start": df.index.min(),
        "end": df.index.max(),
        "max_abs_offset_ms": int(df["offset_ms"].abs().max()),
        "vision_rows": int((df.index < first).sum()),
    }


def _vision_funding_before(
    symbol: str, first: pd.Timestamp, session: Callable[[], Any], data_dir: Path
) -> pd.DataFrame | None:
    """`first`in ayı dahil ve holdout ayından önceki vision fundingRate ayları."""
    first_month, hold = f"{first:%Y-%m}", f"{config.HOLDOUT_START:%Y-%m}"
    keys = []
    for k in bv.list_keys(bv.funding_prefix(symbol), session()):
        month = bv.month_of(k)
        if month is None:
            raise ValueError(f"{symbol}: ayı çözülemeyen fundingRate anahtarı: {k}")
        if month <= first_month and month < hold:
            keys.append(k)
    if not keys:
        return None
    raw_dir = data_dir / "raw"
    rows = [
        r
        for k in keys
        for r in bv.parse_funding_csv(bv.read_zip_member(bv.fetch_file(k, raw_dir, session())))
    ]
    return build_funding_frame(rows, symbol) if rows else None


def _merge_funding(
    symbol: str, api: pd.DataFrame | None, vision: pd.DataFrame | None
) -> pd.DataFrame:
    if api is None and vision is None:
        raise ValueError(f"{symbol}: funding verisi boş (ne API ne data.binance.vision)")
    if vision is None:
        return api
    if api is None:
        return vision
    common = api.index.intersection(vision.index)
    a, v = api.loc[common, "funding_rate"], vision.loc[common, "funding_rate"]
    if not np.allclose(a.to_numpy(), v.to_numpy(), rtol=1e-6, atol=1e-12):
        bad = common[~np.isclose(a.to_numpy(), v.to_numpy(), rtol=1e-6, atol=1e-12)]
        raise ValueError(
            f"{symbol}: API ve vision funding oranı uyuşmuyor ({len(bad)} damga, ilk {bad[0]})"
        )
    before = vision[vision.index < api.index.min()]
    return pd.concat([before, api]).sort_index()


def download_funding_info(session_factory: SessionFactory, data_dir: Path) -> pd.DataFrame:
    with per_thread(session_factory) as session:
        df = fd.fetch_funding_info(session())
    if df.empty:  # D-21: boş yanıt mevcut önbelleği ezmez
        raise ValueError("fundingInfo yanıtı boş; önbellek korunuyor (sessizce boşla ezilmez)")
    _save(df, data_dir / "funding" / "funding_info.parquet")
    return df
