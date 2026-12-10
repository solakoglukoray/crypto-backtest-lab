"""Probability of Backtest Overfitting — CSCV (Bailey, Borwein, López de Prado, Zhu 2014/2017).

Yöntem:
  1. T×N getiri matrisi (satır = zaman, sütun = strateji/parametre) S eşit ardışık bloğa bölünür.
  2. S/2 bloğun her kombinasyonu IS, tümleyeni OOS olur (C(S, S/2) kombinasyon).
  3. IS'de en iyi Sharpe'lı strateji n*; OOS'taki göreli sırası ω = rank / (N+1),
     λ = ln(ω / (1-ω)). Eşitlikte bağlıların ortalama ω'sı (D-24).
  4. PBO = P(λ <= 0): IS'nin en iyisi OOS'ta medyanın altında kalma olasılığı.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    logits: np.ndarray
    n_combinations: int
    n_strategies: int
    n_splits: int
    prob_oos_loss: float  # IS en iyisinin OOS Sharpe'ı < 0 olma oranı


def relative_rank_logit(is_perf: np.ndarray, oos_perf: np.ndarray) -> float:
    is_perf = np.asarray(is_perf, float)[None, :]
    lam = _logits(np.asarray(oos_perf, float)[None, :], _best_mask(is_perf))
    return float(lam[0])


def _best_mask(is_perf: np.ndarray) -> np.ndarray:
    """IS'de en iyi olan(lar). D-24: eşitlikte TÜM bağlı sütunlar seçilir (sütun sırası etkisiz)."""
    return is_perf == is_perf.max(axis=1, keepdims=True)


def _logits(oos: np.ndarray, best: np.ndarray) -> np.ndarray:
    """λ = logit(ω̄); ω = OOS sırası / (N+1), OOS eşitliğinde ortalama sıra. IS'de bağlı birden
    fazla en iyi varsa ω bunların ORTALAMASI (D-24)."""
    n = oos.shape[1]
    rank = stats.rankdata(oos, method="average", axis=1)
    omega = (rank * best).sum(axis=1) / best.sum(axis=1) / (n + 1.0)
    return np.log(omega / (1.0 - omega))


# Sıfır varyans eşiği: std <= ZERO_VAR_REL * |ortalama| ise varyans sıfır sayılır (yuvarlama
# artığı). Gerçek getiri serilerinde std/|ortalama| tipik olarak > 1; sabit seride ~1e-16.
ZERO_VAR_REL = 1e-10
TIE_DECIMALS = 12


def _block_stats(
    m: np.ndarray, n_splits: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """D-9: sütun ortalaması çıkarılmış (demeaned) getirilerle blok istatistikleri.

    Dönüş: (blok toplamları, blok içi kare sapma toplamları M2, blok uzunlukları, kaydırma).
    M2 her blokta iki geçişle (önce blok ortalaması) hesaplanır; naif Σx² − n·x̄² yıkıcı
    sadeleşmeye açıktır.
    """
    shift = m.mean(axis=0)
    d = m - shift
    blocks = np.array_split(np.arange(len(m)), n_splits)
    s1 = np.stack([d[b].sum(axis=0) for b in blocks])
    m2 = np.stack([((d[b] - d[b].mean(axis=0)) ** 2).sum(axis=0) for b in blocks])
    cnt = np.array([len(b) for b in blocks], dtype=float)
    return s1, m2, cnt, shift


def _between_ss(combos: np.ndarray, s1: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """Seçilen blokların ortalamaları arası kare sapma: Σ n_b x̄_b² − N x̄² (demeaned ölçekte
    küçük sayılar; sadeleşme zararsız)."""
    n = combos @ cnt
    return combos @ (s1**2 / cnt[:, None]) - (combos @ s1) ** 2 / n[:, None]


def _sharpe(s1: np.ndarray, m2: np.ndarray, cnt: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Birleşik blokların Sharpe'ı. s1/m2 demeaned toplamlar; sıfır varyans -> 0 (K-29)."""
    n = np.asarray(cnt, dtype=float)
    n = n[:, None] if n.ndim == 1 else n
    mean = s1 / n + shift
    std = np.sqrt(np.maximum(m2, 0.0) / (n - 1.0))
    zero = std <= ZERO_VAR_REL * np.abs(mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(zero | (std == 0), 0.0, mean / std)


def _combo_sharpe(
    combos: np.ndarray, s1: np.ndarray, m2: np.ndarray, cnt: np.ndarray, shift: np.ndarray
) -> np.ndarray:
    m2_total = combos @ m2 + _between_ss(combos, s1, cnt)
    return _sharpe(combos @ s1, m2_total, combos @ cnt, shift)


def _block_constants(m: np.ndarray, n_splits: int) -> tuple[np.ndarray, np.ndarray]:
    """Her blokta sütun sabit mi (min == max) ve sabitse değeri. (S×N, S×N)."""
    blocks = np.array_split(np.arange(len(m)), n_splits)
    lo = np.stack([m[b].min(axis=0) for b in blocks])
    hi = np.stack([m[b].max(axis=0) for b in blocks])
    return lo == hi, lo


def _combo_constant(combos: np.ndarray, const: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Birleşik blokların varyansı TAM sıfır mı (C×N): seçilen tüm bloklar sabit ve aynı
    değerde. Ham veriden kesin karar; demeaned toplamların yuvarlama artığına bakılmaz
    (D-24 testinde bulundu: IS'de hep 0 olan ama toplam ortalaması 0 olmayan sütunun
    Sharpe'ı artık/artık = rastgele çıkıyordu)."""
    sel = combos.astype(bool)[:, :, None]
    all_const = ~np.any(sel & ~const[None], axis=1)
    vmax = np.where(sel, value[None], -np.inf).max(axis=1)
    vmin = np.where(sel, value[None], np.inf).min(axis=1)
    return all_const & (vmax == vmin)


def pbo_cscv(returns: pd.DataFrame, n_splits: int = 16) -> PBOResult:
    m = np.asarray(returns, dtype=float)
    if n_splits < 2 or n_splits % 2:
        raise ValueError(f"n_splits çift ve >= 2 olmalı: {n_splits}")
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("en az 2 stratejili bir getiri matrisi gerekli")
    if m.shape[0] < 2 * n_splits:
        raise ValueError(f"her blokta en az 2 gözlem gerekli (T={m.shape[0]}, S={n_splits})")
    if not np.isfinite(m).all():
        raise ValueError("getiri matrisinde NaN/inf var")
    s1, m2, cnt, shift = _block_stats(m, n_splits)
    const, value = _block_constants(m, n_splits)
    combos = np.array(
        [np.isin(np.arange(n_splits), c) for c in combinations(range(n_splits), n_splits // 2)],
        dtype=float,
    )
    # D-24: matris çarpımının yuvarlaması sütun sırasına göre ~1e-17 değişir; eşitlikler
    # sıradan bağımsız olsun diye periyot başına Sharpe TIE_DECIMALS ondalığa yuvarlanır.
    is_sr = np.round(_combo_sharpe(combos, s1, m2, cnt, shift), TIE_DECIMALS)
    oos_sr = np.round(_combo_sharpe(1.0 - combos, s1, m2, cnt, shift), TIE_DECIMALS)
    is_sr[_combo_constant(combos, const, value)] = 0.0  # K-29: sıfır varyans -> 0
    oos_sr[_combo_constant(1.0 - combos, const, value)] = 0.0
    best = _best_mask(is_sr)
    lam = _logits(oos_sr, best)
    oos_loss = ((oos_sr < 0) * best).sum(axis=1) / best.sum(axis=1)
    return PBOResult(
        pbo=float(np.mean(lam <= 0)),
        logits=lam,
        n_combinations=len(combos),
        n_strategies=m.shape[1],
        n_splits=n_splits,
        prob_oos_loss=float(np.mean(oos_loss)),
    )
