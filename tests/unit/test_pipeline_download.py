"""Ağ yok: S3 listesi, zip+CHECKSUM ve fapi cevapları sahte oturumla verilir."""

import hashlib
import io
import zipfile

import pandas as pd
import pytest

from kripto_lab.data import binance_vision as bv
from kripto_lab.data import loader, pipeline

H = 3_600_000
T0 = 1577836800000  # 2020-01-01


def _zip(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("f.csv", text)
    return buf.getvalue()


def _kline_text(start_ms, n):
    return "".join(
        f"{start_ms + i * H},1,2,0.5,1.5,10,{start_ms + (i + 1) * H - 1},15,3,5,7,0\n"
        for i in range(n)
    )


class _R:
    def __init__(self, text="", content=b"", payload=None):
        self.text, self.content, self._p = text, content, payload
        self.status_code, self.headers = 200, {}

    def json(self):
        return self._p

    def raise_for_status(self):
        pass


def _factory(session):
    return lambda: session


class FakeVision:
    def __init__(self, files: dict[str, bytes], funding=None, bad_checksum=False):
        self.files, self.funding, self.bad = files, funding or [], bad_checksum

    def get(self, url, params=None, timeout=None):
        if url == bv.LISTING_URL:
            keys = sorted(k for k in self.files if k.startswith(params["prefix"]))
            body = "".join(f"<Key>{k}</Key><Key>{k}.CHECKSUM</Key>" for k in keys)
            return _R(text=f"<IsTruncated>false</IsTruncated>{body}")
        if url.endswith("fundingRate"):
            rows = [r for r in self.funding if r["fundingTime"] >= params["startTime"]]
            return _R(payload=rows[: params["limit"]])
        if url.endswith("fundingInfo"):
            return _R(payload=[{"symbol": "X", "fundingIntervalHours": 4, "updateTime": 0}])
        key = url.removeprefix(bv.DOWNLOAD_URL + "/")
        if key.endswith(".CHECKSUM"):
            data = self.files[key.removesuffix(".CHECKSUM")]
            digest = "0" * 64 if self.bad else hashlib.sha256(data).hexdigest()
            return _R(text=f"{digest}  f.zip")
        return _R(content=self.files[key])


def test_download_klines_monthly_plus_daily(tmp_path):
    m, d = bv.kline_prefixes("BTCUSDT", "klines")
    files = {
        f"{m}BTCUSDT-1h-2020-01.zip": _zip(_kline_text(T0, 3)),
        f"{d}BTCUSDT-1h-2020-02-01.zip": _zip(_kline_text(T0 + 31 * 24 * H, 2)),
    }
    rep = pipeline.download_klines("BTCUSDT", "klines", _factory(FakeVision(files)), tmp_path)
    assert rep["rows"] == 5 and rep["files"] == 2
    df = pd.read_parquet(loader.kline_path("BTCUSDT", "klines", tmp_path))
    assert len(df) == 5
    assert (tmp_path / "raw" / f"{m}BTCUSDT-1h-2020-01.zip").exists()  # önbellek


def test_checksum_mismatch_raises(tmp_path):
    m, _ = bv.kline_prefixes("BTCUSDT", "klines")
    files = {f"{m}BTCUSDT-1h-2020-01.zip": _zip(_kline_text(T0, 1))}
    with pytest.raises(ValueError, match="checksum"):
        pipeline.download_klines(
            "BTCUSDT", "klines", _factory(FakeVision(files, bad_checksum=True)), tmp_path
        )


def test_download_metrics_and_empty(tmp_path):
    p = bv.metrics_prefix("BTCUSDT")
    text = "create_time,symbol,sum_open_interest\n2021-01-01 00:00:00,BTCUSDT,5\n"
    rep = pipeline.download_metrics(
        "BTCUSDT",
        _factory(FakeVision({f"{p}BTCUSDT-metrics-2021-01-01.zip": _zip(text)})),
        tmp_path,
    )
    assert rep["rows"] == 1
    assert pipeline.download_metrics("ETHUSDT", _factory(FakeVision({})), tmp_path)["files"] == 0


def test_download_funding_and_info(tmp_path):
    fund = [
        {"fundingTime": T0 + i * 8 * H, "fundingRate": "0.0001", "markPrice": ""} for i in range(5)
    ]
    rep = pipeline.download_funding("BTCUSDT", _factory(FakeVision({}, funding=fund)), tmp_path)
    assert rep["rows"] == 5 and rep["max_abs_offset_ms"] == 0
    info = pipeline.download_funding_info(_factory(FakeVision({})), tmp_path)
    assert info["fundingIntervalHours"].tolist() == [4]


def test_days_missing_inside_monthly_file_are_filled_from_daily(tmp_path):
    """Gerçek vaka: BTCUSDT markPriceKlines aylık 2021-07 dosyasında 1 Temmuz eksik,
    ama günlük dosyası var. Hat bu günü günlük dosyadan doldurmalı."""
    m, d = bv.kline_prefixes("BTCUSDT", "markPriceKlines")
    day2 = T0 + 24 * H
    files = {
        # aylık dosya: 1 Ocak'ın 24 saati yok, 2 Ocak'tan başlıyor (2 gün)
        f"{m}BTCUSDT-1h-2020-01.zip": _zip(_kline_text(day2, 48)),
        f"{d}BTCUSDT-1h-2020-01-01.zip": _zip(_kline_text(T0, 24)),
        f"{d}BTCUSDT-1h-2020-01-02.zip": _zip(_kline_text(day2, 24)),
    }
    rep = pipeline.download_klines("BTCUSDT", "mark", _factory(FakeVision(files)), tmp_path)
    df = pd.read_parquet(loader.kline_path("BTCUSDT", "mark", tmp_path))
    assert len(df) == 72
    assert df.index.min() == pd.Timestamp("2020-01-01", tz="UTC")
    assert rep["filled_from_daily"] == ["2020-01-01"]


def test_remaining_gaps_reported_after_fill(tmp_path):
    m, _ = bv.kline_prefixes("BTCUSDT", "klines")
    text = _kline_text(T0, 2) + _kline_text(T0 + 5 * H, 1)  # 3 saat eksik, günlük dosya yok
    files = {f"{m}BTCUSDT-1h-2020-01.zip": _zip(text)}
    rep = pipeline.download_klines("BTCUSDT", "klines", _factory(FakeVision(files)), tmp_path)
    assert rep["missing_hours"] == 3


def test_empty_kline_listing_raises(tmp_path):
    with pytest.raises(ValueError, match="bulunamadı"):
        pipeline.download_klines("BTCUSDT", "klines", _factory(FakeVision({})), tmp_path)


# --- D-6 -------------------------------------------------------------------------------------


def _monthly_files(n_months=6):
    m, _ = bv.kline_prefixes("BTCUSDT", "klines")
    files = {}
    start = pd.Timestamp("2020-01-01", tz="UTC")
    for k in range(n_months):
        t0 = start + pd.DateOffset(months=k)
        hours = int(((t0 + pd.DateOffset(months=1)) - t0) / pd.Timedelta(hours=1))
        files[f"{m}BTCUSDT-1h-{t0:%Y-%m}.zip"] = _zip(
            _kline_text(int(t0.timestamp() * 1000), hours)
        )
    return files


def test_d6_each_worker_thread_uses_its_own_session(tmp_path):
    import threading

    files = _monthly_files()
    made: list = []
    users: dict = {}
    lock = threading.Lock()

    class Tracking(FakeVision):
        def get(self, url, params=None, timeout=None):
            with lock:
                users.setdefault(id(self), set()).add(threading.get_ident())
            return super().get(url, params, timeout)

    def factory():
        s = Tracking(files)
        with lock:
            made.append(s)
        return s

    pipeline.download_klines("BTCUSDT", "klines", factory, tmp_path)
    assert len(made) >= 2  # ana iş parçacığı + en az bir işçi
    assert all(len(threads) == 1 for threads in users.values())  # hiçbir oturum paylaşılmadı


def test_d6_cached_zip_is_reverified_and_redownloaded_if_corrupt(tmp_path):
    files = _monthly_files(1)
    key = next(iter(files))
    session = FakeVision(files)
    raw = tmp_path / "raw"
    bv.fetch_file(key, raw, session)
    cached = raw / key
    assert (raw / (key + ".CHECKSUM")).exists()
    cached.write_bytes(b"PK-bozuk")
    data = bv.fetch_file(key, raw, session)
    assert data == files[key]
    assert cached.read_bytes() == files[key]


def test_d6_cached_zip_without_sidecar_gets_checksum_verified(tmp_path):
    files = _monthly_files(1)
    key = next(iter(files))
    raw = tmp_path / "raw"
    (raw / key).parent.mkdir(parents=True)
    (raw / key).write_bytes(files[key])  # eski önbellek: checksum dosyası yok
    assert bv.fetch_file(key, raw, FakeVision(files)) == files[key]
    assert (raw / (key + ".CHECKSUM")).exists()


# --- D-10: benzersiz geçici dosya, oturum kapatma, yeniden indirme sayımı -----------------------


def test_d10_temp_names_unique_with_pid(tmp_path):
    import os

    from kripto_lab.data import fsutil

    target = tmp_path / "a" / "x.zip"
    names = {fsutil.unique_tmp(target).name for _ in range(50)}
    assert len(names) == 50
    assert all(str(os.getpid()) in n and n.startswith("x.zip.") for n in names)
    assert all(fsutil.unique_tmp(target).parent == target.parent for _ in range(3))


def test_d10_atomic_write_cleans_temp_on_failure(tmp_path, monkeypatch):
    from pathlib import Path

    from kripto_lab.data import fsutil

    target = tmp_path / "x.bin"

    def boom(self, other):
        raise OSError("disk dolu")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError):
        fsutil.atomic_write_bytes(target, b"veri")
    assert list(tmp_path.iterdir()) == []  # yarım geçici dosya kalmadı


def test_d10_atomic_parquet_save_leaves_no_temp(tmp_path):
    from kripto_lab.data import fsutil

    df = pd.DataFrame({"a": [1.0, 2.0]})
    fsutil.atomic_save_parquet(df, tmp_path / "d" / "f.parquet")
    assert [p.name for p in (tmp_path / "d").iterdir()] == ["f.parquet"]


def test_d10_thread_sessions_are_closed_after_download(tmp_path):
    import threading

    files = _monthly_files()
    made: list = []
    lock = threading.Lock()

    class Closable(FakeVision):
        closed = False

        def close(self):
            self.closed = True

    def factory():
        s = Closable(files)
        with lock:
            made.append(s)
        return s

    pipeline.download_klines("BTCUSDT", "klines", factory, tmp_path)
    pipeline.download_metrics("BTCUSDT", factory, tmp_path)
    assert made and all(s.closed for s in made)


def test_d10_sessions_closed_even_on_error(tmp_path):
    made: list = []

    class Closable(FakeVision):
        closed = False

        def close(self):
            self.closed = True

    def factory():
        s = Closable({})
        made.append(s)
        return s

    with pytest.raises(ValueError):
        pipeline.download_klines("BTCUSDT", "klines", factory, tmp_path)
    assert made and all(s.closed for s in made)


def test_d10_redownloads_from_cache_are_counted_in_report(tmp_path):
    files = _monthly_files(2)
    pipeline.download_klines("BTCUSDT", "klines", _factory(FakeVision(files)), tmp_path)
    first = sorted(files)[0]
    (tmp_path / "raw" / first).write_bytes(b"PK-bozuk")
    rep = pipeline.download_klines("BTCUSDT", "klines", _factory(FakeVision(files)), tmp_path)
    assert rep["redownloaded"] == [first]
    assert rep["from_cache"] == len(files) - 1


def test_d10_fetch_stats_counts_each_outcome(tmp_path):
    files = _monthly_files(1)
    key = next(iter(files))
    raw = tmp_path / "raw"
    stats = bv.FetchStats()
    bv.fetch_file(key, raw, FakeVision(files), stats)
    bv.fetch_file(key, raw, FakeVision(files), stats)
    (raw / key).write_bytes(b"bozuk")
    bv.fetch_file(key, raw, FakeVision(files), stats)
    assert stats.snapshot() == {"downloaded": 1, "from_cache": 1, "redownloaded": [key]}


# --- D-13: fundingInfo yanıt doğrulaması --------------------------------------------------------


class _InfoSession:
    def __init__(self, payload):
        self.payload = payload

    def get(self, url, params=None, timeout=None):
        return _R(payload=self.payload)


def test_d13_funding_info_parses_update_time_ms():
    from kripto_lab.data import funding as fd

    df = fd.fetch_funding_info(
        _InfoSession([{"symbol": "X", "fundingIntervalHours": 4, "updateTime": 1700000000123}])
    )
    assert df["updateTime"].iloc[0] == pd.Timestamp(1700000000123, unit="ms", tz="UTC")
    assert df["fundingIntervalHours"].dtype.kind == "i"


def test_d13_funding_info_missing_update_time_is_explicit():
    from kripto_lab.data import funding as fd

    df = fd.fetch_funding_info(
        _InfoSession(
            [
                {"symbol": "A", "fundingIntervalHours": 8, "updateTime": 1700000000000},
                {"symbol": "B", "fundingIntervalHours": 8, "disclaimer": True},
            ]
        )
    )
    assert df["has_update_time"].tolist() == [True, False]
    assert pd.isna(df["updateTime"].iloc[1])


@pytest.mark.parametrize(
    "payload",
    [
        {"code": -1121, "msg": "hata"},  # liste değil
        [["X", 8]],  # öğe dict değil
        [{"fundingIntervalHours": 8}],  # symbol yok
        [{"symbol": "X"}],  # aralık yok
        [{"symbol": "X", "fundingIntervalHours": "sekiz"}],
        [{"symbol": "X", "fundingIntervalHours": 0}],
        [{"symbol": "X", "fundingIntervalHours": 8, "updateTime": "dün"}],
    ],
)
def test_d13_funding_info_rejects_malformed(payload):
    from kripto_lab.data import funding as fd

    with pytest.raises(ValueError):
        fd.fetch_funding_info(_InfoSession(payload))


# --- G-14: evren hacmi için günlük (1d) mumlar --------------------------------------------------


def _daily_files(months):
    m, _ = bv.kline_prefixes("XUSDT", "klines", interval="1d")
    out = {}
    for ym in months:
        t0 = pd.Timestamp(f"{ym}-01", tz="UTC")
        n = (t0 + pd.DateOffset(months=1) - t0).days
        rows = "\n".join(
            f"{int((t0 + pd.Timedelta(days=i)).timestamp() * 1000)},1,2,0.5,1.5,10,0,{1000 + i},5,1,1,0"
            for i in range(n)
        )
        out[f"{m}XUSDT-1d-{ym}.zip"] = _zip(rows + "\n")
    return out


def test_g14_daily_klines_skip_holdout_months_and_load_locked(tmp_path):
    files = _daily_files(["2019-11", "2025-11", "2025-12", "2026-01"])
    rep = pipeline.download_daily_klines("XUSDT", _factory(FakeVision(files)), tmp_path)
    assert rep["files"] == 2  # 2025-12 ve sonrası İNDİRİLMEZ (K-08)
    raw = list((tmp_path / "raw").rglob("*.zip"))
    assert not any("2025-12" in p.name or "2026-01" in p.name for p in raw)
    df = loader.load_daily_klines("XUSDT", data_dir=tmp_path)
    assert df.index.min() == pd.Timestamp("2019-11-01", tz="UTC")
    assert df.index.max() == pd.Timestamp("2025-11-30", tz="UTC")
    assert df["quote_volume"].iloc[0] == 1000


def test_g14_daily_klines_missing_listing_is_explicit(tmp_path):
    rep = pipeline.download_daily_klines("XUSDT", _factory(FakeVision({})), tmp_path)
    assert rep["files"] == 0 and rep["note"]


def test_g14_daily_klines_include_daily_files_for_months_without_monthly(tmp_path):
    """HIGH (silent-failure): aylık dosyası olan sembolde, aylık dosyası OLMAYAN ay (ör. delist
    ayı) günlük dosyalardan alınmalı; sessizce atlanmamalı."""
    files = _daily_files(["2023-04"])
    _, d = bv.kline_prefixes("XUSDT", "klines", interval="1d")
    for day in range(1, 11):
        t = pd.Timestamp(f"2023-05-{day:02d}", tz="UTC")
        row = f"{int(t.timestamp() * 1000)},1,2,0.5,1.5,10,0,77,5,1,1,0\n"
        files[f"{d}XUSDT-1d-2023-05-{day:02d}.zip"] = _zip(row)
    pipeline.download_daily_klines("XUSDT", _factory(FakeVision(files)), tmp_path)
    df = loader.load_daily_klines("XUSDT", data_dir=tmp_path)
    assert df.index.max() == pd.Timestamp("2023-05-10", tz="UTC")


# --- G-14: API geçmişi kesik semboller (ticker yeniden kullanımı) için vision funding ----------


def _vision_funding(symbol, ym, rate="0.0001"):
    t0 = pd.Timestamp(f"{ym}-01", tz="UTC")
    n = (t0 + pd.DateOffset(months=1) - t0).days * 3
    rows = "".join(f"{int(t0.timestamp() * 1000) + i * 8 * H},8,{rate}\n" for i in range(n))
    key = f"{bv.UM}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
    return {key: _zip("calc_time,funding_interval_hours,last_funding_rate\n" + rows)}


def test_parse_funding_csv_vision_format():
    raw = b"calc_time,funding_interval_hours,last_funding_rate\n1667260800000,8,0.00001179\n"
    rows = bv.parse_funding_csv(raw)
    assert rows == [{"fundingTime": 1667260800000, "fundingRate": "0.00001179"}]


def test_funding_months_before_api_history_come_from_vision(tmp_path):
    """LITUSDT: API geçmişi 2025-12'de başlıyor (ticker yeniden kullanıldı); vision aylık
    fundingRate dosyaları (SHA256) API'nin ilk damgasından önceki ayları doldurur."""
    files = {**_vision_funding("XUSDT", "2020-01"), **_vision_funding("XUSDT", "2020-02")}
    t_api = int(pd.Timestamp("2020-03-01", tz="UTC").timestamp() * 1000)
    api = [{"fundingTime": t_api + i * 8 * H, "fundingRate": "0.0002"} for i in range(3)]
    rep = pipeline.download_funding("XUSDT", _factory(FakeVision(files, funding=api)), tmp_path)
    df = loader.load_funding("XUSDT", data_dir=tmp_path)
    assert df.index.min() == pd.Timestamp("2020-01-01", tz="UTC")
    assert len(df) == 31 * 3 + 29 * 3 + 3 and rep["vision_rows"] == 31 * 3 + 29 * 3
    assert df.loc["2020-03-01", "funding_rate"].iloc[0] == pytest.approx(0.0002)  # API öncelikli


def test_vision_and_api_overlap_must_agree(tmp_path):
    files = _vision_funding("XUSDT", "2020-01", rate="0.0001")
    t_api = int(pd.Timestamp("2020-01-20", tz="UTC").timestamp() * 1000)
    api = [{"fundingTime": t_api + i * 8 * H, "fundingRate": "0.0009"} for i in range(3)]
    with pytest.raises(ValueError, match="uyuşmuyor"):
        pipeline.download_funding("XUSDT", _factory(FakeVision(files, funding=api)), tmp_path)


def test_api_only_when_api_covers_history(tmp_path):
    fund = [{"fundingTime": T0 + i * 8 * H, "fundingRate": "0.0001"} for i in range(5)]
    rep = pipeline.download_funding("XUSDT", _factory(FakeVision({}, funding=fund)), tmp_path)
    assert rep["rows"] == 5 and rep["vision_rows"] == 0
