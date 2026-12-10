"""Veri kalite kontrolleri: tekrar, boşluk, OHLC tutarlılığı, funding damgaları/aralıkları."""

from __future__ import annotations

import numpy as np
import pandas as pd

from kripto_lab.config import ALLOWED_FUNDING_INTERVALS_H


def duplicate_index(df: pd.DataFrame) -> pd.Index:
    return df.index[df.index.duplicated()]


def find_gaps(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    step = pd.Timedelta(freq)
    idx = df.index.sort_values().unique()
    diffs = idx[1:] - idx[:-1]
    mask = diffs > step
    prev = idx[:-1][mask]
    nxt = idx[1:][mask]
    return pd.DataFrame(
        {
            "gap_start": prev + step,
            "gap_end": nxt - step,
            "missing_bars": ((nxt - prev) // step - 1).astype("int64"),
        }
    ).reset_index(drop=True)


def unexpected_gaps(gaps: pd.DataFrame, known: list[dict]) -> pd.DataFrame:
    """config/known_gaps.json'da belgelenmiş (incelenmiş) boşlukları çıkarır. Saat dilimi
    belirtilmemiş damgalar UTC kabul edilir."""
    known_set = {(_utc(k["gap_start"]), int(k["missing_bars"])) for k in known}
    keep = np.array(
        [
            (_utc(row.gap_start), int(row.missing_bars)) not in known_set
            for row in gaps.itertuples(index=False)
        ],
        dtype=bool,
    )
    return gaps[keep].reset_index(drop=True)


def _utc(ts: object) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def ohlc_violations(df: pd.DataFrame) -> pd.DataFrame:
    o, h, lo, c = df["open"], df["high"], df["low"], df["close"]
    bad = (
        (lo > o)
        | (lo > c)
        | (h < o)
        | (h < c)
        | (lo > h)
        | df[["open", "high", "low", "close"]].isna().any(axis=1)
    )
    return df[bad]


def off_hour_stamps(df: pd.DataFrame) -> pd.Index:
    idx = df.index
    return idx[idx != idx.floor("h")]


def funding_interval_violations(df: pd.DataFrame) -> pd.Series:
    hours = df.index.to_series().diff().dropna().dt.total_seconds() / 3600.0
    allowed = {float(h) for h in ALLOWED_FUNDING_INTERVALS_H}
    return hours[~hours.isin(allowed)]
