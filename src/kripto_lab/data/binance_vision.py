"""data.binance.vision: listeleme, indirme, checksum ve CSV ayrıştırma.

İndirilen dosyalar güvenilmeyen veridir: zip yalnızca bellekte açılır, diske çıkarılmaz,
içerik yalnızca pandas.read_csv ile sayısal olarak okunur.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from kripto_lab.data.fsutil import atomic_write_bytes
from kripto_lab.data.http import get_with_retry

log = logging.getLogger(__name__)

LISTING_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DOWNLOAD_URL = "https://data.binance.vision"
UM = "data/futures/um"

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]
KEEP_KLINE = ["open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume"]

_KEY_RE = re.compile(r"<Key>([^<]+)</Key>")
_TRUNC_RE = re.compile(r"<IsTruncated>(true|false)</IsTruncated>")
_MONTH_RE = re.compile(r"-(\d{4})-(\d{2})\.zip$")
_DAY_RE = re.compile(r"-(\d{4})-(\d{2})-(\d{2})\.zip$")
_SHA_RE = re.compile(r"^([0-9a-fA-F]{64})")
_MICROSECOND_THRESHOLD = 10**14  # ms damgası ~1.7e12, µs damgası ~1.7e15
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+)*$")
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # zip bombasına karşı


def kline_prefixes(symbol: str, kind: str, interval: str = "1h") -> tuple[str, str]:
    """(aylık, günlük) S3 önekleri. kind: 'klines' veya 'markPriceKlines'."""
    return (
        f"{UM}/monthly/{kind}/{symbol}/{interval}/",
        f"{UM}/daily/{kind}/{symbol}/{interval}/",
    )


def metrics_prefix(symbol: str) -> str:
    return f"{UM}/daily/metrics/{symbol}/"


def parse_listing(xml_text: str) -> tuple[list[str], bool]:
    if "<ListBucketResult" not in xml_text[:500] and "<IsTruncated>" not in xml_text:
        raise ValueError(f"beklenmeyen S3 listesi (ListBucketResult yok): {xml_text[:200]!r}")
    keys = _KEY_RE.findall(xml_text)
    m = _TRUNC_RE.search(xml_text)
    return keys, bool(m and m.group(1) == "true")


def list_keys(prefix: str, session: Any) -> list[str]:
    """Önek altındaki .zip anahtarları (CHECKSUM hariç), S3 marker sayfalaması ile."""
    out: list[str] = []
    marker = ""
    while True:
        params = {"delimiter": "/", "prefix": prefix}
        if marker:
            params["marker"] = marker
        resp = get_with_retry(session, LISTING_URL, params=params)
        keys, truncated = parse_listing(resp.text)
        out.extend(k for k in keys if k.endswith(".zip"))
        if not truncated or not keys:
            return out
        marker = keys[-1]


_PREFIX_RE = re.compile(r"<CommonPrefixes>\s*<Prefix>([^<]+)</Prefix>")
_NEXT_RE = re.compile(r"<NextMarker>([^<]+)</NextMarker>")


def list_prefixes(prefix: str, session: Any) -> list[str]:
    """Önek altındaki alt klasör adları (ör. tüm semboller), S3 marker sayfalamasıyla."""
    out: list[str] = []
    marker = ""
    while True:
        params = {"delimiter": "/", "prefix": prefix}
        if marker:
            params["marker"] = marker
        text = get_with_retry(session, LISTING_URL, params=params).text
        _, truncated = parse_listing(text)
        found = _PREFIX_RE.findall(text)
        out.extend(p.removeprefix(prefix).rstrip("/") for p in found)
        if not truncated:
            return out
        nxt = _NEXT_RE.search(text)
        if not nxt and not found:
            raise ValueError(f"S3 listesi kesik ama devam işareti yok: {prefix}")
        marker = nxt.group(1) if nxt else found[-1]


def month_of(key: str) -> str | None:
    m = _MONTH_RE.search(key)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    d = _DAY_RE.search(key)
    return f"{d.group(1)}-{d.group(2)}" if d else None


def plan_files(monthly: list[str], daily: list[str], start: pd.Timestamp) -> list[str]:
    """Aylık dosyaları tercih et; aylık dosyası olmayan aylar için günlük dosyaları kullan."""
    start_month = start.strftime("%Y-%m")
    months_with_file = {month_of(k) for k in monthly}
    plan = [k for k in monthly if (month_of(k) or "") >= start_month]
    plan += [
        k
        for k in daily
        if (month_of(k) or "") >= start_month and month_of(k) not in months_with_file
    ]
    return sorted(plan, key=lambda k: (month_of(k) or "", k))


def verify_checksum(data: bytes, checksum_text: str) -> bool:
    m = _SHA_RE.match(checksum_text.strip())
    return bool(m) and hashlib.sha256(data).hexdigest() == m.group(1).lower()


def read_zip_member(data: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if len(names) != 1:
            raise ValueError(f"zip içinde tek dosya bekleniyordu, bulundu: {names}")
        size = zf.getinfo(names[0]).file_size
        if size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError(f"zip üyesi çok büyük: {size} bayt")
        return zf.read(names[0])


def _to_utc(ms_or_us: pd.Series) -> pd.DatetimeIndex:
    if ms_or_us.empty:
        raise ValueError("CSV boş: hiç satır yok")
    values = ms_or_us.astype("int64")
    unit = "us" if values.iloc[0] > _MICROSECOND_THRESHOLD else "ms"
    return pd.DatetimeIndex(pd.to_datetime(values, unit=unit, utc=True)).as_unit("ns")


def parse_kline_csv(raw: bytes) -> pd.DataFrame:
    first = raw.split(b"\n", 1)[0]
    has_header = first[:1].isalpha()
    df = pd.read_csv(
        io.BytesIO(raw),
        header=0 if has_header else None,
        names=None if has_header else KLINE_COLUMNS,
    )
    df.columns = KLINE_COLUMNS
    idx = _to_utc(df["open_time"])
    out = df[KEEP_KLINE].astype("float64")
    out.index = idx.rename("open_time")
    return out


def funding_prefix(symbol: str) -> str:
    return f"{UM}/monthly/fundingRate/{symbol}/"


def parse_funding_csv(raw: bytes) -> list[dict]:
    """Aylık fundingRate CSV'si (calc_time, funding_interval_hours, last_funding_rate) -> API
    biçimli kayıtlar ({fundingTime, fundingRate}); `funding.normalize_funding` ile işlenir."""
    df = pd.read_csv(io.BytesIO(raw), dtype={"last_funding_rate": str})
    missing = {"calc_time", "last_funding_rate"} - set(df.columns)
    if missing:
        raise ValueError(f"fundingRate CSV'sinde sütun eksik: {sorted(missing)}")
    return [
        {"fundingTime": int(t), "fundingRate": r}
        for t, r in zip(df["calc_time"], df["last_funding_rate"], strict=True)
    ]


def parse_metrics_csv(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    idx = pd.DatetimeIndex(pd.to_datetime(df["create_time"], utc=True)).as_unit("ns")
    out = df.drop(columns=["create_time", "symbol"], errors="ignore").astype("float64")
    out.index = idx.rename("create_time")
    return out


OUTCOMES = ("download", "cache", "redownload")


class FetchCounts(TypedDict):
    downloaded: int
    from_cache: int
    redownloaded: list[str]


@dataclass
class FetchStats:
    """fetch_file sonuç sayacı (iş parçacığı güvenli). D-10: önbellekten yeniden indirilen
    (checksum tutmayan) dosyalar raporda sayılır."""

    downloaded: int = 0
    from_cache: int = 0
    redownloaded: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def add(self, outcome: str, key: str) -> None:
        if outcome not in OUTCOMES:
            raise ValueError(f"bilinmeyen indirme sonucu: {outcome!r} ({key})")
        with self._lock:
            if outcome == "cache":
                self.from_cache += 1
            elif outcome == "redownload":
                self.redownloaded.append(key)
            else:
                self.downloaded += 1

    def snapshot(self) -> FetchCounts:
        with self._lock:
            return {
                "downloaded": self.downloaded,
                "from_cache": self.from_cache,
                "redownloaded": sorted(self.redownloaded),
            }


def fetch_file(key: str, raw_dir: Path, session: Any, stats: FetchStats | None = None) -> bytes:
    """Dosyayı indirip SHA256 checksum doğrular; zip ve .CHECKSUM yan dosyası raw_dir altında
    önbelleklenir. Önbellekten okurken de yeniden doğrulanır (D-6); bozuksa yeniden indirilir
    ve `stats` içinde sayılır (D-10).
    """
    stats = stats if stats is not None else FetchStats()
    local = _safe_local_path(raw_dir, key)
    sidecar = local.with_name(local.name + ".CHECKSUM")
    outcome = "download"
    if local.exists():
        data = local.read_bytes()
        checksum = (
            sidecar.read_text(encoding="utf-8") if sidecar.exists() else _checksum(key, session)
        )
        if verify_checksum(data, checksum):
            if not sidecar.exists():
                atomic_write_bytes(sidecar, checksum.encode("utf-8"))
            stats.add("cache", key)
            return data
        log.warning("önbellekteki dosya checksum tutmuyor, yeniden indiriliyor: %s", key)
        outcome = "redownload"
    data = get_with_retry(session, f"{DOWNLOAD_URL}/{key}").content
    checksum = _checksum(key, session)
    if not verify_checksum(data, checksum):
        raise ValueError(f"checksum uyuşmuyor: {key}")
    atomic_write_bytes(local, data)
    atomic_write_bytes(sidecar, checksum.encode("utf-8"))
    stats.add(outcome, key)
    return data


def _checksum(key: str, session: Any) -> str:
    return get_with_retry(session, f"{DOWNLOAD_URL}/{key}.CHECKSUM").text


def _safe_local_path(raw_dir: Path, key: str) -> Path:
    """S3 anahtarını raw_dir altında bir yola çevirir; dışarı kaçan anahtarları reddeder.

    Denetim SÖZCÜKSEL (normpath): yalnızca kök çözülür. Dosya yolunu `resolve()` etmek Windows'ta
    başka iş parçacığı aynı klasörde yazarken anlık yanlış yol dönebiliyordu (aralıklı
    "güvensiz anahtar" hatası). Anahtar zaten güvenli karakter kümesi ve `..` yasağıyla süzülür.
    """
    parts = key.split("/")
    if not _SAFE_KEY_RE.match(key) or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"güvensiz anahtar: {key!r}")
    root = raw_dir.resolve()
    local = Path(os.path.normpath(root.joinpath(*parts)))
    if not local.is_relative_to(root):
        raise ValueError(f"güvensiz anahtar (raw_dir dışı): {key!r}")
    return local
