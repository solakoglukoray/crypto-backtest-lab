import pandas as pd

from kripto_lab.data import quality


def _bars(times, o=100.0, h=101.0, low=99.0, c=100.5):
    idx = pd.DatetimeIndex(pd.to_datetime(times, utc=True), name="open_time")
    return pd.DataFrame({"open": o, "high": h, "low": low, "close": c}, index=idx)


def test_duplicates_detected():
    df = _bars(["2020-01-01 00:00", "2020-01-01 00:00", "2020-01-01 01:00"])
    assert quality.duplicate_index(df).tolist() == [pd.Timestamp("2020-01-01", tz="UTC")]


def test_gaps_detected_with_missing_count():
    df = _bars(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 05:00"])
    gaps = quality.find_gaps(df, "1h")
    assert len(gaps) == 1
    assert gaps.iloc[0]["missing_bars"] == 3
    assert gaps.iloc[0]["gap_start"] == pd.Timestamp("2020-01-01 02:00", tz="UTC")


def test_no_gaps():
    df = _bars(pd.date_range("2020-01-01", periods=5, freq="1h"))
    assert quality.find_gaps(df, "1h").empty


def test_ohlc_violations():
    df = _bars(pd.date_range("2020-01-01", periods=3, freq="1h"))
    df.iloc[1, df.columns.get_loc("close")] = 150.0  # close > high
    df.iloc[2, df.columns.get_loc("low")] = 100.2  # low > open
    v = quality.ohlc_violations(df)
    assert list(v.index) == list(df.index[1:])


def test_off_hour_funding_stamps():
    idx = pd.to_datetime(["2020-01-01 08:00:00", "2020-01-01 16:00:30"], utc=True)
    df = pd.DataFrame({"funding_rate": 0.0}, index=idx)
    assert quality.off_hour_stamps(df).tolist() == [idx[1]]


def test_funding_interval_violations_allows_1_2_4_8():
    idx = pd.to_datetime(
        [
            "2020-01-01 00:00",
            "2020-01-01 08:00",
            "2020-01-01 12:00",
            "2020-01-01 14:00",
            "2020-01-01 15:00",
            "2020-01-02 07:00",
        ],
        utc=True,
    )
    df = pd.DataFrame({"funding_rate": 0.0}, index=idx)
    v = quality.funding_interval_violations(df)
    assert v.tolist() == [16.0]
    assert v.index[0] == idx[-1]


def test_filter_known_gaps():
    gaps = pd.DataFrame(
        {
            "gap_start": pd.to_datetime(["2020-02-01 02:00", "2021-01-01 00:00"], utc=True),
            "gap_end": pd.to_datetime(["2020-02-01 03:00", "2021-01-01 00:00"], utc=True),
            "missing_bars": [2, 1],
        }
    )
    known = [{"gap_start": "2020-02-01T02:00:00Z", "missing_bars": 2}]
    left = quality.unexpected_gaps(gaps, known)
    assert left["gap_start"].tolist() == [pd.Timestamp("2021-01-01", tz="UTC")]


def test_unexpected_gaps_empty_keeps_columns():
    empty = quality.find_gaps(_bars(pd.date_range("2020-01-01", periods=3, freq="1h")), "1h")
    out = quality.unexpected_gaps(empty, [])
    assert out.empty and list(out.columns) == ["gap_start", "gap_end", "missing_bars"]


def test_unexpected_gaps_matches_naive_known_timestamp_as_utc():
    gaps = pd.DataFrame(
        {
            "gap_start": pd.to_datetime(["2020-02-01 02:00:00"], utc=True),
            "gap_end": pd.to_datetime(["2020-02-01 03:00:00"], utc=True),
            "missing_bars": [2],
        }
    )
    assert quality.unexpected_gaps(
        gaps, [{"gap_start": "2020-02-01 02:00", "missing_bars": 2}]
    ).empty
