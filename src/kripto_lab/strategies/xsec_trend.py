"""G-14 geniş evren trend portföyü — K-36 ÖN KAYDI (docs/BEYIN.md). Listede olmayan varyasyon yok.

Günlük karar (d gününün kapanışı = 23:00 barının kapanışı; d+1 00:00 açılışında uygulanır):
  1. Sinyal s_i = ensemble TSMOM (C ailesi): mean(sign(C_d / C_(d−L) − 1)), L ∈ {20, 40, 80, 160};
     LF: max(s, 0). Kıyas: s = +1.
  2. Ham ağırlık w_i = s_i × (1/σ_i) / Σ_{j ∈ evren, σ_j tanımlı} (1/σ_j); σ = 30 günlük std ×
     √365.25. Normalizasyona sinyali 0 olan evren üyeleri de girer.
  3. Portföy vol hedefi: e = w × 0.30 / σ_p, σ_p = √(wᵀ Σ w), Σ = son 30 günlük getiri örnek
     kovaryansı × 365.25. Brüt Σ|e| ≤ 2 (aşarsa orantılı).
  4. F denemeleri: long iken 7 günlük yıllık funding > %30 -> o sembolün long'u yarıya (tavandan
     sonra; G-04 D ailesi tanımı).
  5. Bant: ay başı uygulanan kararlarda (d+1 ayın 1'i) tüm hedefler birebir (K-33); arada sembol
     başına %25 bant (K-14/K-28); bant sonrası brüt > 2 ise hepsi orantılı 2'ye.
`members` satırı d: sembol d+1 00:00'da geçerli evrende mi (ay başı seçimi, K-36).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kripto_lab.config import DAYS_PER_YEAR
from kripto_lab.strategies import trend

TARGET_VOL = 0.30
GROSS_CAP = 2.0
BAND = 0.25
VOL_WINDOW = 30
ENSEMBLE_LOOKBACKS = trend.ENSEMBLE_LOOKBACKS
FUNDING_THRESHOLD = trend.FUNDING_THRESHOLD
FUNDING_CUT = trend.FUNDING_CUT
DAY = pd.Timedelta(days=1)
CAP_TOL = 1e-9


@dataclass(frozen=True)
class Trial:
    name: str
    long_only: bool
    funding_filter: bool
    constant_signal: bool = False


TRIALS: dict[str, Trial] = {
    "U-LF": Trial("U-LF", long_only=True, funding_filter=False),
    "U-LS": Trial("U-LS", long_only=False, funding_filter=False),
    "U-LF-F": Trial("U-LF-F", long_only=True, funding_filter=True),
    "U-LS-F": Trial("U-LS-F", long_only=False, funding_filter=True),
}
BENCHMARK = Trial("U-BENCH", long_only=True, funding_filter=False, constant_signal=True)


# --- yapı taşları ------------------------------------------------------------------------------


def raw_weights(signal: pd.Series, vol: pd.Series) -> pd.Series:
    """s_i × (1/σ_i) / Σ (1/σ_j). K-36: payda σ'sı tanımlı TÜM üyeler; σ tanımsız / ≤ 0 olan
    sembol paydaya girmez, ağırlığı 0. Sinyali tanımsız üye flat (ağırlık 0) ama paydada kalır."""
    ok = vol.notna() & (vol > 0)
    inv = (1.0 / vol[ok]).astype(float)
    out = pd.Series(0.0, index=signal.index)
    if inv.empty:
        return out
    out[ok] = signal[ok].fillna(0.0) * inv / inv.sum()
    return out


def scale_to_target(
    p: pd.Series, returns: pd.DataFrame, target_vol: float = TARGET_VOL, cap: float = GROSS_CAP
) -> pd.Series:
    """e = p × target / σ_p (σ_p = √(pᵀΣp), Σ = örnek kovaryans × 365.25); Σ|e| ≤ cap."""
    active = p[p != 0]
    if active.empty:
        return p * 0.0
    cov = returns[active.index].cov(ddof=1).to_numpy() * DAYS_PER_YEAR
    var = float(active.to_numpy() @ cov @ active.to_numpy())
    if not np.isfinite(var):
        raise ValueError(f"portföy varyansı tanımsız: {list(active.index)}")
    if var <= 0:
        return p * 0.0
    e = p * (target_vol / np.sqrt(var))
    gross = float(e.abs().sum())
    return e * (cap / gross) if gross > cap else e


def signals(closes: pd.DataFrame, trial: Trial) -> pd.DataFrame:
    if trial.constant_signal:
        return pd.DataFrame(1.0, index=closes.index, columns=closes.columns).where(closes.notna())
    sig = pd.concat(
        {c: trend.ensemble_signal(closes[c], ENSEMBLE_LOOKBACKS) for c in closes.columns}, axis=1
    )
    return sig.clip(lower=0.0) if trial.long_only else sig


def _band_step(target: np.ndarray, current: np.ndarray, band: float) -> np.ndarray:
    flip = np.sign(target) != np.sign(current)
    with np.errstate(divide="ignore", invalid="ignore"):
        moved = (current != 0) & (np.abs(target - current) / np.abs(current) > band)
    return np.where(flip | moved, target, current)


def cap_gross(target: np.ndarray, cap: float = GROSS_CAP) -> np.ndarray:
    """Brüt > cap ise orantılı küçült; kayan nokta gürültüsü (göreli 1e-9) küçültme sayılmaz
    (aksi halde tavandaki portföy her gün minik sahte işlem üretir)."""
    gross = float(np.abs(target).sum())
    return target * (cap / gross) if gross > cap * (1 + CAP_TOL) else target


def funding_for_members(
    funding: Mapping[str, pd.DataFrame], members: pd.DataFrame, closes: pd.DataFrame
) -> pd.DataFrame:
    """F denemeleri için 7 günlük yıllık funding; yalnızca evren üyesi VE fiyatı olan günlerde
    (delist sonrası üyelik günlerinde sembol zaten flat). D-18: eksik damga / NaN HATA."""
    out = pd.DataFrame(np.nan, index=members.index, columns=members.columns)
    need = members.to_numpy(bool) & closes.notna().to_numpy()
    for j, s in enumerate(members.columns):
        days = members.index[need[:, j]]
        if len(days):
            out.loc[days, s] = trend.funding_annualized_7d(funding[s], days).to_numpy()
    return out


def daily_targets(
    closes: pd.DataFrame,
    members: pd.DataFrame,
    trial: Trial,
    funding_ann: pd.DataFrame | None = None,
    band: float | None = BAND,
) -> pd.DataFrame:
    """Günlük hedef maruziyet (gün × sembol; d kararı d+1 00:00'da uygulanır)."""
    if trial.funding_filter and funding_ann is None:
        raise ValueError(f"{trial.name}: funding filtresi funding verisi gerektirir")
    if not members.index.equals(closes.index) or list(members.columns) != list(closes.columns):
        raise ValueError("members ile closes aynı gün/sembol eksenine sahip olmalı")
    rets = closes.pct_change(fill_method=None)
    vol = rets.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std(ddof=1) * np.sqrt(DAYS_PER_YEAR)
    sig = signals(closes, trial)
    rebalance = (closes.index + DAY).day == 1
    out = np.zeros(closes.shape)
    current = np.zeros(closes.shape[1])
    for k, d in enumerate(closes.index):
        target = _target_for_day(k, d, members, sig, vol, rets, trial, funding_ann)
        if band is not None and not rebalance[k]:
            target = cap_gross(_band_step(target, current, band))
        current = target
        out[k] = current
    return pd.DataFrame(out, index=closes.index, columns=closes.columns)


def _target_for_day(
    k: int,
    d: pd.Timestamp,
    members: pd.DataFrame,
    sig: pd.DataFrame,
    vol: pd.DataFrame,
    rets: pd.DataFrame,
    trial: Trial,
    funding_ann: pd.DataFrame | None,
) -> np.ndarray:
    cols = members.columns[members.iloc[k].to_numpy(bool)]
    target = pd.Series(0.0, index=members.columns)
    if len(cols) == 0:
        return target.to_numpy()
    s, v = sig.iloc[k][cols], vol.iloc[k][cols]
    window = rets.iloc[max(k - VOL_WINDOW + 1, 0) : k + 1][cols]
    defined = v.notna() & (v > 0) & window.notna().all()  # K-36: σ tanımlı üyeler paydada
    p = raw_weights(s[defined], v[defined])
    e = scale_to_target(p, window[p.index])
    if trial.funding_filter and funding_ann is not None:
        f = funding_ann.loc[d, e.index]
        longs = e > 0
        if (longs & f.isna()).any():
            missing = list(e.index[longs & f.isna()])
            raise ValueError(f"{d:%Y-%m-%d}: long sembolde 7 günlük funding tanımsız: {missing}")
        e = e.where(~(longs & (f > FUNDING_THRESHOLD)), e * FUNDING_CUT)
    target[e.index] = e
    return target.to_numpy()
