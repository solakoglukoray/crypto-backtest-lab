"""Demo strateji (YALNIZCA motoru göstermek için, optimizasyon YOK):
günlük kapanış > 200 günlük SMA ise long, değilse flat.

Günlük kapanış, günün son 1h barının kapanışıdır (K-02). Sinyal o barda üretilir;
motor onu bir sonraki barın (ertesi gün 00:00) açılışında uygular.
"""

from __future__ import annotations

import pandas as pd

NAME = "demo_sma_daily"
DEFAULT_WINDOW_DAYS = 200


def positions(bars: pd.DataFrame, window_days: int = DEFAULT_WINDOW_DAYS) -> pd.Series:
    close = bars["close"]
    # D-15: seri gün ortasında başlıyorsa ilk (eksik) gün SMA'ya sayılmaz
    if len(close) and close.index[0] != close.index[0].floor("D"):
        close = close[close.index >= close.index[0].floor("D") + pd.Timedelta(days=1)]
    day = close.index.floor("D")
    last_bar_of_day = close.groupby(day).tail(1)
    # Serinin son günü 23:00 barına ulaşmadıysa gün kapanmamıştır -> o gün için sinyal yok
    is_final_partial = (last_bar_of_day.index == close.index[-1]) & (
        last_bar_of_day.index.hour != 23
    )
    daily_close = last_bar_of_day[~is_final_partial]
    sma = daily_close.rolling(window_days, min_periods=window_days).mean()
    signal = (daily_close > sma).astype(float).where(sma.notna(), 0.0)
    # ısınma (SMA yok) ve atlanan eksik ilk gün boyunca pozisyon yok
    return signal.reindex(bars.index).ffill().fillna(0.0).rename("position")
