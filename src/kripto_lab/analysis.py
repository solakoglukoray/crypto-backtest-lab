"""Rapor yardımcıları (G-04): rejim ayrımı (G-09'un hafif sürümü, K-28), yıllık getiri,
defter özetleri (funding ödenen/tahsil edilen, ortalama kaldıraç)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from kripto_lab.config import DAYS_PER_YEAR

SMA_DAYS = 200
SLOPE_DAYS = 20
SLOPE_THRESHOLD = 0.01  # K-28: 200g SMA'nın 20 günlük değişimi > +%1 boğa, < −%1 ayı
REGIMES = ("boğa", "ayı", "yatay")


def classify(sma_change: pd.Series) -> pd.Series:
    out = pd.Series(np.where(sma_change > SLOPE_THRESHOLD, "boğa", "yatay"), index=sma_change.index)
    out[sma_change < -SLOPE_THRESHOLD] = "ayı"
    return out.where(sma_change.notna())


def regimes(daily_close: pd.Series) -> pd.Series:
    """d gününün etiketi d − 1 kapanışına kadarki veriden (D-17: o günün kapanışı görülmez)."""
    sma = daily_close.rolling(SMA_DAYS, min_periods=SMA_DAYS).mean()
    return classify(sma / sma.shift(SLOPE_DAYS) - 1.0).shift(1)


def yearly_returns(daily_returns: pd.Series) -> pd.Series:
    return (1.0 + daily_returns).groupby(daily_returns.index.year).prod() - 1.0


def regime_table(daily_returns: pd.Series, regime: pd.Series) -> pd.DataFrame:
    """Rejim başına gün sayısı, yıllık ortalama getiri (ort × 365.25) ve Sharpe."""
    reg = regime.reindex(daily_returns.index)
    rows = {}
    for name in REGIMES:
        r = daily_returns[reg == name]
        std = r.std(ddof=1) if len(r) > 1 else 0.0
        rows[name] = {
            "gün": len(r),
            "yıllık_ort_getiri": float(r.mean() * DAYS_PER_YEAR) if len(r) else np.nan,
            "sharpe": float(r.mean() / std * np.sqrt(DAYS_PER_YEAR)) if std > 0 else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def single_regime_winner(table: pd.DataFrame) -> str | None:
    """Yalnızca TEK rejimde pozitif yıllık getiri varsa o rejim (G-09 işareti), yoksa None."""
    seen = table[table["gün"] > 0]
    winners = seen.index[seen["yıllık_ort_getiri"] > 0]
    return str(winners[0]) if len(winners) == 1 and len(seen) > 1 else None


def ledger_summary(ledger: pd.DataFrame) -> dict[str, float]:
    exposure = ledger["exposure"].abs()
    in_market = exposure[exposure > 0]
    funding = ledger["funding"]
    return {
        "costs_paid": float(ledger["fee"].sum() + ledger["slippage"].sum()),
        "funding_paid": float(funding[funding > 0].sum()),
        "funding_received": float(-funding[funding < 0].sum()),
        "avg_leverage": float(exposure.mean()),
        "avg_leverage_in_market": float(in_market.mean()) if len(in_market) else 0.0,
    }


def portfolio_gross_exposure(
    equities: Sequence[pd.Series], exposures: Sequence[pd.Series]
) -> pd.Series:
    """D-23: portföyün bar başına brüt kaldıracı = Σ özsermaye_i × |maruziyet_i| / Σ özsermaye_i
    (alt hesap kaldıraçlarının ÖZSERMAYE AĞIRLIKLI ortalaması; düz ortalama değil)."""
    if len(equities) != len(exposures) or not equities:
        raise ValueError("özsermaye ve maruziyet listeleri aynı uzunlukta ve dolu olmalı")
    eq = pd.concat(list(equities), axis=1)
    ex = pd.concat(list(exposures), axis=1).abs()
    if not eq.index.equals(ex.index) or eq.isna().any().any() or ex.isna().any().any():
        raise ValueError("özsermaye/maruziyet indeksleri uyuşmuyor veya NaN var")
    total = eq.sum(axis=1)
    weighted = (eq.to_numpy() * ex.to_numpy()).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(total > 0, weighted / total, 0.0)
    return pd.Series(out, index=eq.index, name="gross_exposure")
