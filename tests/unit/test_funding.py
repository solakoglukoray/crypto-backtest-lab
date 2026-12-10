import pandas as pd
import pytest

from kripto_lab.data import funding

H = 3_600_000  # ms


class _Resp:
    def __init__(self, payload, status=200, headers=None):
        self._payload = payload
        self.status_code = status
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _Session:
    """Sahte fapi oturumu: startTime'dan itibaren en fazla `limit` kayıt döndürür."""

    def __init__(self, times_ms, fail_first=0):
        self.times = times_ms
        self.calls = []
        self.fail_first = fail_first

    def get(self, url, params=None, timeout=None):
        self.calls.append(dict(params))
        if self.fail_first:
            self.fail_first -= 1
            return _Resp({}, status=429, headers={"Retry-After": "0"})
        start = params["startTime"]
        end = params.get("endTime", 10**15)
        rows = [t for t in self.times if start <= t <= end][: params["limit"]]
        return _Resp(
            [
                {
                    "symbol": params["symbol"],
                    "fundingTime": t,
                    "fundingRate": "0.0001",
                    "markPrice": "",
                }
                for t in rows
            ]
        )


def test_fetch_paginates_until_exhausted_without_duplicates():
    times = [i * 8 * H for i in range(2500)]
    s = _Session(times)
    rows = funding.fetch_funding_history(
        "BTCUSDT", 0, 10**15, session=s, limit=1000, sleep=lambda _: None
    )
    assert [r["fundingTime"] for r in rows] == times
    assert len(s.calls) == 3
    assert s.calls[1]["startTime"] == times[999] + 1


def test_fetch_retries_on_429():
    s = _Session([0, 8 * H], fail_first=2)
    rows = funding.fetch_funding_history("BTCUSDT", 0, 10**15, session=s, sleep=lambda _: None)
    assert len(rows) == 2


def test_normalize_rounds_small_offsets_to_hour_and_keeps_raw():
    raw = [
        {"fundingTime": 8 * H + 9, "fundingRate": "0.0001", "markPrice": ""},
        {"fundingTime": 16 * H, "fundingRate": "-0.0002", "markPrice": "100.5"},
    ]
    df = funding.normalize_funding(raw)
    assert df.index.name == "funding_time"
    assert list(df.index) == [
        pd.Timestamp("1970-01-01 08:00", tz="UTC"),
        pd.Timestamp("1970-01-01 16:00", tz="UTC"),
    ]
    assert df["offset_ms"].tolist() == [9, 0]
    assert df["funding_rate"].tolist() == pytest.approx([0.0001, -0.0002])
    assert pd.isna(df["mark_price"].iloc[0])
    assert df["mark_price"].iloc[1] == pytest.approx(100.5)


def test_normalize_drops_exact_duplicates():
    raw = [{"fundingTime": 0, "fundingRate": "0.0001", "markPrice": ""}] * 2
    assert len(funding.normalize_funding(raw)) == 1


def test_intervals_hours_irregular():
    idx = pd.to_datetime([0, 8 * H, 12 * H, 13 * H, 15 * H], unit="ms", utc=True)
    df = pd.DataFrame({"funding_rate": 0.0}, index=idx)
    assert funding.funding_intervals_hours(df).tolist() == [8.0, 4.0, 1.0, 2.0]


def test_interval_changes_reports_transitions():
    hours = [0, 8, 16, 24, 28, 32, 33, 34]
    idx = pd.to_datetime([h * H for h in hours], unit="ms", utc=True)
    df = pd.DataFrame({"funding_rate": 0.0}, index=idx)
    ch = funding.interval_changes(df)
    assert ch["interval_h"].tolist() == [8.0, 4.0, 1.0]
    assert ch.index[1] == pd.Timestamp("1970-01-02 04:00", tz="UTC")
