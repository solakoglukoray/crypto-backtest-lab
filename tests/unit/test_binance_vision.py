import hashlib
import io
import zipfile

import pandas as pd
import pytest

from kripto_lab.data import binance_vision as bv

ROW1 = "1577836800000,7189.43,7190.52,7170.15,7171.55,2449.049,1577840399999,17576424.4,3688,996.198,7149370.7,0"
ROW2 = "1577840400000,7171.43,7225,7171.10,7210.24,3865.038,1577843999999,27838046.0,6635,2340.878,16860294.0,0"
HEADER = (
    "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
    "taker_buy_volume,taker_buy_quote_volume,ignore"
)


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def test_parse_kline_csv_without_header():
    df = bv.parse_kline_csv(f"{ROW1}\n{ROW2}\n".encode())
    assert list(df.index) == [
        pd.Timestamp("2020-01-01 00:00", tz="UTC"),
        pd.Timestamp("2020-01-01 01:00", tz="UTC"),
    ]
    assert df.index.name == "open_time"
    assert df.loc[df.index[0], "open"] == pytest.approx(7189.43)
    assert {"open", "high", "low", "close", "volume", "quote_volume", "count"} <= set(df.columns)


def test_parse_kline_csv_with_header_equals_without_header():
    a = bv.parse_kline_csv(f"{ROW1}\n{ROW2}\n".encode())
    b = bv.parse_kline_csv(f"{HEADER}\n{ROW1}\n{ROW2}\n".encode())
    pd.testing.assert_frame_equal(a, b)


def test_parse_kline_csv_microsecond_timestamps():
    row = ROW1.replace("1577836800000", "1577836800000000", 1)
    df = bv.parse_kline_csv(f"{row}\n".encode())
    assert df.index[0] == pd.Timestamp("2020-01-01 00:00", tz="UTC")


def test_parse_metrics_csv():
    text = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2026-11-30 00:00:00,BTCUSDT,99558.486,5972104955.37,3.74,2.08,3.25,1.26\n"
    )
    df = bv.parse_metrics_csv(text.encode())
    assert df.index[0] == pd.Timestamp("2026-11-30 00:00", tz="UTC")
    assert df.index.name == "create_time"
    assert df["sum_open_interest"].iloc[0] == pytest.approx(99558.486)
    assert "symbol" not in df.columns


def test_read_single_csv_from_zip():
    data = _zip("X.csv", "hello")
    assert bv.read_zip_member(data) == b"hello"


def test_read_zip_rejects_multiple_members():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.csv", "1")
        zf.writestr("b.csv", "2")
    with pytest.raises(ValueError):
        bv.read_zip_member(buf.getvalue())


def test_verify_checksum():
    data = b"abc"
    digest = hashlib.sha256(data).hexdigest()
    assert bv.verify_checksum(data, f"{digest}  X.zip\n")
    assert not bv.verify_checksum(data, f"{'0' * 64}  X.zip\n")


def test_plan_files_prefers_monthly_and_fills_missing_months_with_daily():
    monthly = [
        "p/monthly/BTCUSDT-1h-2020-01.zip",
        "p/monthly/BTCUSDT-1h-2020-02.zip",
    ]
    daily = [
        "p/daily/BTCUSDT-1h-2020-02-01.zip",  # aylık var -> atlanır
        "p/daily/BTCUSDT-1h-2020-03-01.zip",
        "p/daily/BTCUSDT-1h-2020-03-02.zip",
    ]
    plan = bv.plan_files(monthly, daily, start=pd.Timestamp("2020-01-01", tz="UTC"))
    assert plan == [
        "p/monthly/BTCUSDT-1h-2020-01.zip",
        "p/monthly/BTCUSDT-1h-2020-02.zip",
        "p/daily/BTCUSDT-1h-2020-03-01.zip",
        "p/daily/BTCUSDT-1h-2020-03-02.zip",
    ]


def test_plan_files_respects_start():
    monthly = ["p/BTCUSDT-1h-2019-12.zip", "p/BTCUSDT-1h-2020-01.zip"]
    plan = bv.plan_files(monthly, [], start=pd.Timestamp("2020-01-01", tz="UTC"))
    assert plan == ["p/BTCUSDT-1h-2020-01.zip"]


def test_parse_listing_extracts_keys_and_truncation():
    xml = (
        "<ListBucketResult><IsTruncated>true</IsTruncated>"
        "<Contents><Key>a/b.zip</Key></Contents>"
        "<Contents><Key>a/b.zip.CHECKSUM</Key></Contents></ListBucketResult>"
    )
    keys, truncated = bv.parse_listing(xml)
    assert keys == ["a/b.zip", "a/b.zip.CHECKSUM"]
    assert truncated is True


class _FakeResp:
    def __init__(self, text="", content=b"", status=200):
        self.text = text
        self.content = content
        self.status_code = status
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _FakeSession:
    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        return _FakeResp(text=self.pages.pop(0))


def test_list_keys_paginates_with_marker():
    p1 = "<IsTruncated>true</IsTruncated><Key>x/1.zip</Key><Key>x/1.zip.CHECKSUM</Key>"
    p2 = "<IsTruncated>false</IsTruncated><Key>x/2.zip</Key>"
    s = _FakeSession([p1, p2])
    keys = bv.list_keys("x/", session=s)
    assert keys == ["x/1.zip", "x/2.zip"]  # CHECKSUM dosyaları elenir
    assert s.calls[1]["marker"] == "x/1.zip.CHECKSUM"


@pytest.mark.parametrize(
    "key",
    [
        "../evil.zip",
        "data/../../evil.zip",
        "C:/Windows/evil.zip",
        "/abs/evil.zip",
        r"data\..\evil.zip",
    ],
)
def test_fetch_file_rejects_keys_escaping_raw_dir(tmp_path, key):
    """Güvenlik: S3 listesinden gelen anahtar raw_dir dışına yazdıramaz."""
    with pytest.raises(ValueError, match="güvensiz"):
        bv.fetch_file(key, tmp_path / "raw", session=None)
    assert not (tmp_path / "evil.zip").exists()


def test_read_zip_rejects_oversized_member(monkeypatch):
    monkeypatch.setattr(bv, "MAX_UNCOMPRESSED_BYTES", 3)
    with pytest.raises(ValueError, match="büyük"):
        bv.read_zip_member(_zip("X.csv", "hello"))


def test_parse_kline_csv_empty_raises_clear_error():
    with pytest.raises(ValueError, match="boş"):
        bv.parse_kline_csv(HEADER.encode() + b"\n")


def test_parse_listing_rejects_non_listing_xml():
    with pytest.raises(ValueError, match="ListBucketResult"):
        bv.parse_listing("<Error><Code>AccessDenied</Code></Error>")


def test_list_prefixes_paginates_and_skips_self():
    pages = [
        "<ListBucketResult><IsTruncated>true</IsTruncated><Prefix>p/</Prefix>"
        "<CommonPrefixes><Prefix>p/AUSDT/</Prefix></CommonPrefixes>"
        "<NextMarker>p/AUSDT/</NextMarker></ListBucketResult>",
        "<ListBucketResult><IsTruncated>false</IsTruncated><Prefix>p/</Prefix>"
        "<CommonPrefixes><Prefix>p/BUSDT/</Prefix></CommonPrefixes></ListBucketResult>",
    ]
    calls = []

    class S:
        def get(self, url, params=None, timeout=None):
            calls.append(dict(params))

            class R:
                status_code, headers = 200, {}
                text = pages[len(calls) - 1]

                def raise_for_status(self):
                    pass

            return R()

    assert bv.list_prefixes("p/", S()) == ["AUSDT", "BUSDT"]
    assert calls[1]["marker"] == "p/AUSDT/"
