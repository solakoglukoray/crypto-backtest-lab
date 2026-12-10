import pandas as pd

from kripto_lab.data import pipeline

H = 3_600_000


def _csv(start_ms, n, header=False):
    lines = []
    if header:
        lines.append(
            "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
            "taker_buy_volume,taker_buy_quote_volume,ignore"
        )
    for i in range(n):
        t = start_ms + i * H
        lines.append(f"{t},1,2,0.5,1.5,10,{t + H - 1},15,3,5,7,0")
    return ("\n".join(lines) + "\n").encode()


def test_build_frame_concats_sorts_and_dedups():
    files = {
        "b": _csv(2 * H, 3, header=True),  # 2,3,4
        "a": _csv(0, 3),  # 0,1,2  -> 2 tekrar ediyor
    }
    df, report = pipeline.build_frame(list(files), lambda k: files[k], kind="kline")
    assert len(df) == 5
    assert df.index.is_monotonic_increasing
    assert report["duplicates_dropped"] == 1
    assert report["files"] == 2


def test_build_frame_metrics():
    text = (
        b"create_time,symbol,sum_open_interest,sum_open_interest_value\n"
        b"2026-11-30 00:05:00,BTCUSDT,1.0,2.0\n"
    )
    df, _ = pipeline.build_frame(["k"], lambda k: text, kind="metrics")
    assert df.index[0] == pd.Timestamp("2026-11-30 00:05", tz="UTC")


def test_build_funding_frame():
    raw = [{"fundingTime": i * 8 * H, "fundingRate": "0.0001", "markPrice": ""} for i in range(3)]
    df = pipeline.build_funding_frame(raw)
    assert len(df) == 3
    assert df.index.name == "funding_time"


def test_build_frame_reports_conflicting_duplicates():
    a = _csv(0, 2)
    b = _csv(H, 2).replace(b",1,2,0.5,1.5,", b",9,9,0.5,1.5,", 1)  # aynı damga, farklı değer
    df, report = pipeline.build_frame(["a", "b"], {"a": a, "b": b}.__getitem__, kind="kline")
    assert report["duplicates_dropped"] == 1
    assert report["conflicting_duplicates"] == 1
    assert df.loc[pd.Timestamp(H, unit="ms", tz="UTC"), "open"] == 1.0  # ilk gelen (aylık) korunur


def test_build_frame_empty_keys_raises():
    import pytest

    with pytest.raises(ValueError, match="dosya yok"):
        pipeline.build_frame([], lambda k: b"", kind="kline")
