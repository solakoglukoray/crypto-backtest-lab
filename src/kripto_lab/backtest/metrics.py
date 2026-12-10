"""Performans metrikleri (rf = 0).

D-8: Sharpe / Sortino / volatilite varsayılan olarak GÜNLÜK getiriden hesaplanır (saatlik
getiriler güne bileşik toplanır). Saatlik gözlemler gün içinde otokorelasyonlu ve çoğu
zaman sıfırdır; bağımsız sayılırsa istatistik aşırı güvenli olur.
D-12: tüm yıllıklandırma 365.25 günlük yıl ile (saatlik: 365.25 × 24).
Maks. düşüş saatlik özsermaye eğrisinden (gün içi dipler kaybolmasın).
"""

from __future__ import annotations

from typing import Literal, TypedDict

import numpy as np
import pandas as pd

from kripto_lab.config import DAYS_PER_YEAR, HOURS_PER_YEAR

YEAR = pd.Timedelta(days=DAYS_PER_YEAR)
BAR = pd.Timedelta(hours=1)
Freq = Literal["1D", "1h"]
PERIODS_PER_YEAR: dict[str, float] = {"1D": DAYS_PER_YEAR, "1h": HOURS_PER_YEAR}


class Metrics(TypedDict):
    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float


def period_returns(equity: pd.Series, initial: float) -> pd.Series:
    """Başlangıç özsermayesi öne eklenerek bar getirileri; çöküş (<=0) sonrası 0."""
    values = np.r_[initial, equity.to_numpy(dtype=float)]
    return pd.Series(_simple_returns(values), index=equity.index)


def _simple_returns(values: np.ndarray) -> np.ndarray:
    prev = values[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(prev > 0, values[1:] / prev - 1.0, 0.0)


def daily_returns(equity: pd.Series, initial: float) -> pd.Series:
    """Gün sonu özsermayesinden (UTC gün, son bar) günlük getiri; ilk gün başlangıca göre."""
    day_end = equity.groupby(equity.index.floor("D")).last()
    values = np.r_[initial, day_end.to_numpy(dtype=float)]
    return pd.Series(_simple_returns(values), index=day_end.index)


def aggregate_daily(returns: pd.Series) -> pd.Series:
    """Saatlik getiri serisini UTC günlerine bileşik toplar."""
    return (1.0 + returns).groupby(returns.index.floor("D")).prod() - 1.0


def max_drawdown(equity: pd.Series, initial: float = 1.0) -> float:
    values = np.r_[initial, equity.to_numpy(dtype=float)]
    peak = np.maximum.accumulate(values)
    dd = np.where(peak > 0, values / peak - 1.0, 0.0)
    return float(dd.min())


def holding_stats(exposure: pd.Series) -> tuple[float, float]:
    """(ortalama elde tutma süresi [SAAT], piyasada kalma oranı [bar]) — D-5.

    Dönem = aynı yönde kesintisiz pozisyon; süre = son barın kapanışı - ilk barın açılışı
    (takvim süresi, dönem içindeki veri boşlukları dahil). Yön değişimi yeni dönemdir.
    `exposure` 1h barlı DatetimeIndex taşımalıdır.
    """
    side = np.sign(exposure.to_numpy(dtype=float))
    if not len(side):
        return 0.0, 0.0
    in_market = float((side != 0).mean())
    starts = np.flatnonzero((side != 0) & (np.r_[0, side[:-1]] != side))
    ends = np.flatnonzero((side != 0) & (np.r_[side[1:], 0] != side))
    if not len(starts):
        return 0.0, in_market
    idx = pd.DatetimeIndex(exposure.index)
    durations = (idx[ends] + BAR) - idx[starts]
    return float(np.mean(durations / pd.Timedelta(hours=1))), in_market


def _cagr(growth: float, years: float) -> float:
    if growth <= 0:
        return -1.0
    try:
        return growth ** (1.0 / years) - 1.0
    except OverflowError:  # çok kısa pencerede dev kazanç: yıllıklaştırma anlamsız
        return float("inf")


def sharpe_of(returns: pd.Series | np.ndarray, periods_per_year: float) -> float:
    """Yıllık Sharpe; sıfır varyansta 0 (K-29: rf = 0'da nakitte durmak gerçekten 0).
    D-19: NaN/inf getiri HATA (sessizce 0 olmaz)."""
    r = np.asarray(returns, dtype=float)
    if not np.isfinite(r).all():
        raise ValueError(f"getiri serisinde NaN/inf var ({int((~np.isfinite(r)).sum())} adet)")
    std = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    return float(r.mean() / std * np.sqrt(periods_per_year)) if std > 0 else 0.0


def compute(equity: pd.Series, initial: float = 1.0, freq: Freq = "1D") -> Metrics:
    """Metrikler. `freq` Sharpe/Sortino/vol'ün hangi getiri sıklığıyla hesaplanacağı."""
    if freq not in PERIODS_PER_YEAR:
        raise ValueError(f"freq '1D' veya '1h' olmalı: {freq!r}")
    r = daily_returns(equity, initial) if freq == "1D" else period_returns(equity, initial)
    ann = np.sqrt(PERIODS_PER_YEAR[freq])
    final = float(equity.iloc[-1])
    years = (equity.index[-1] - equity.index[0] + BAR) / YEAR
    cagr = _cagr(final / initial, years)
    std = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    mean = float(r.mean())
    downside = float(np.sqrt(np.mean(np.minimum(r.to_numpy(), 0.0) ** 2)))
    mdd = max_drawdown(equity, initial)
    return {
        "total_return": final / initial - 1.0,
        "cagr": float(cagr),
        "volatility": std * ann,
        "sharpe": sharpe_of(r, PERIODS_PER_YEAR[freq]),
        "sortino": _ratio(mean * ann, downside),
        "max_drawdown": mdd,
        "calmar": _ratio(cagr, abs(mdd)),
    }


def _ratio(num: float, den: float) -> float:
    """D-19: payda 0 iken (zarar günü / düşüş yok) pay > 0 ise +inf, pay = 0 ise 0 (K-29),
    pay < 0 ise -inf. En iyi durum en kötü durum gibi 0 görünmez."""
    if den > 0:
        return float(num / den)
    return float(np.sign(num) * np.inf) if num != 0 else 0.0
