"""Deflated Sharpe Ratio — Bailey & López de Prado (2014), "The Deflated Sharpe Ratio".

Tüm Sharpe değerleri PERİYOT başına (yıllıklaştırılmamış). Basıklık Pearson (normal = 3).
D-8: kabul kararı GÜNLÜK getiriyle verilir (`deflated_sharpe_daily`); saatlik gözlemler
gün içinde otokorelasyonlu olduğundan gözlem sayısını şişirir ve DSR'yi iyimser yapar.

  PSR(SR*) = Φ( (SR - SR*) √(T-1) / √(1 - γ3 SR + (γ4 - 1)/4 SR²) )
  SR0      = √V[SR_n] · ((1-γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e)))   (γ: Euler–Mascheroni)
  DSR      = PSR(SR0)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from kripto_lab.backtest.metrics import aggregate_daily

EULER_GAMMA = 0.5772156649015329
DSR_THRESHOLD = 0.95  # K-09
DEDUP_KEYS = ("kind", "strategy", "symbol", "params", "data_start", "data_end")


@dataclass(frozen=True)
class DSRResult:
    dsr: float
    sr: float
    sr0: float
    n_obs: int
    n_trials: int
    var_trial_sr: float
    skew: float
    kurtosis: float

    @property
    def passes(self) -> bool:
        return self.dsr > DSR_THRESHOLD


def probabilistic_sharpe_ratio(
    sr: float, sr_benchmark: float, n_obs: int, skew: float, kurtosis: float
) -> float:
    if n_obs < 2:
        raise ValueError("PSR için en az 2 gözlem gerekli")
    denom_sq = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2
    if denom_sq <= 0:
        raise ValueError(f"PSR paydası pozitif değil ({denom_sq}); momentler tutarsız")
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(denom_sq)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """N bağımsız denemenin beklenen en büyük Sharpe'ı (gerçek SR = 0 altında)."""
    if n_trials < 1:
        raise ValueError("deneme sayısı en az 1 olmalı")
    if var_trial_sr < 0:
        raise ValueError("Sharpe varyansı negatif olamaz")
    if n_trials == 1:
        return 0.0
    q1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    q2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_trial_sr) * ((1.0 - EULER_GAMMA) * q1 + EULER_GAMMA * q2))


def deflated_sharpe_from_stats(
    sr: float, n_obs: int, skew: float, kurtosis: float, n_trials: int, var_trial_sr: float
) -> DSRResult:
    if not all(np.isfinite(x) for x in (sr, skew, kurtosis, var_trial_sr)):
        raise ValueError(
            f"DSR girdileri sonlu olmalı: sr={sr}, skew={skew}, kurt={kurtosis}, var={var_trial_sr}"
        )
    sr0 = expected_max_sharpe(n_trials, var_trial_sr)
    value = probabilistic_sharpe_ratio(sr, sr0, n_obs, skew, kurtosis)
    return DSRResult(value, sr, sr0, n_obs, n_trials, var_trial_sr, skew, kurtosis)


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int, var_trial_sr: float) -> DSRResult:
    """OOS getiri serisinden DSR. var_trial_sr periyot başına Sharpe varyansıdır."""
    r = pd.Series(returns, dtype=float)
    if r.isna().any():
        raise ValueError("getiri serisinde NaN var")
    std = r.std(ddof=1)
    if not std > 0:
        raise ValueError("getiri serisinin varyansı sıfır")
    return deflated_sharpe_from_stats(
        sr=float(r.mean() / std),
        n_obs=len(r),
        skew=float(stats.skew(r)),
        kurtosis=float(stats.kurtosis(r, fisher=False)),
        n_trials=n_trials,
        var_trial_sr=var_trial_sr,
    )


def deflated_sharpe_daily(
    hourly_returns: pd.Series, n_trials: int, var_trial_sr: float
) -> DSRResult:
    """Saatlik getirileri UTC günlerine bileşik toplayıp günlük DSR (D-8).

    `var_trial_sr` GÜNLÜK (periyot başına) Sharpe varyansıdır: `trial_stats(..., 365.25)`.
    """
    if not isinstance(hourly_returns.index, pd.DatetimeIndex):
        raise ValueError("günlüğe toplamak için DatetimeIndex gerekli")
    return deflated_sharpe_ratio(aggregate_daily(hourly_returns), n_trials, var_trial_sr)


def trial_stats(
    path: Path,
    periods_per_year: float,
    kinds: set[str] | None = None,
    strategy: str | None = None,
    symbol: str | None = None,
) -> tuple[int, float]:
    """(deneme sayısı, periyot başına Sharpe varyansı) — deneme defterinden.

    Satırlar tür/strateji/sembole göre süzülür; aynı (tür, strateji, sembol, parametre,
    veri aralığı) tekrarları (yeniden çalıştırmalar) bir kez, EN SON değeriyle sayılır.
    Sharpe yıllıktır (√periods_per_year ile ölçeklenmiş); varyans periyot başına çevrilir.
    """
    if not path.exists():
        raise ValueError(f"deneme defteri yok: {path}")
    latest: dict[tuple, float] = {}  # yeniden koşuda EN SON değer (güncel metrik tanımı)
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(DEDUP_KEYS + ("sharpe",)) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"deneme defterinde eksik sütun(lar): {sorted(missing)}")
        for row in reader:
            if kinds is not None and row.get("kind") not in kinds:
                continue
            if strategy is not None and row.get("strategy") != strategy:
                continue
            if symbol is not None and row.get("symbol") != symbol:
                continue
            value = float(row["sharpe"])
            if not np.isfinite(value):
                raise ValueError(f"defterde sonlu olmayan Sharpe var: {row}")
            latest[tuple(row.get(k) for k in DEDUP_KEYS)] = value
    sharpes = list(latest.values())
    if len(sharpes) < 2:
        raise ValueError(f"varyans için en az 2 deneme gerekli ({path}: {len(sharpes)})")
    return len(sharpes), float(np.var(sharpes, ddof=1) / periods_per_year)
