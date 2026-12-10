"""PBO — Combinatorially Symmetric Cross-Validation (Bailey, Borwein, López de Prado, Zhu)."""

from math import comb

import numpy as np
import pandas as pd
import pytest

from kripto_lab.validation import pbo


def _noise(n_obs=3200, n_strat=20, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.01, (n_obs, n_strat)))


def test_pure_noise_grid_has_pbo_about_half_or_more():
    res = pbo.pbo_cscv(_noise(), n_splits=16)
    assert res.n_combinations == comb(16, 8)
    assert res.pbo >= 0.4


def test_noise_pbo_is_stable_across_seeds_around_half():
    vals = [pbo.pbo_cscv(_noise(seed=s), n_splits=16).pbo for s in range(5)]
    assert 0.35 <= np.mean(vals) <= 0.65


def test_injected_true_edge_gives_low_pbo():
    m = _noise(seed=3)
    m[0] = m[0] + 0.002  # gerçek avantaj: saatlik SR ~0.2
    res = pbo.pbo_cscv(m, n_splits=16)
    assert res.pbo < 0.1


def test_logit_definition_and_rank():
    # IS'de en iyi olan OOS'ta da en iyiyse w = N/(N+1) -> logit > 0
    is_perf = np.array([0.1, 0.5, 0.3])
    oos_perf = np.array([0.0, 0.9, 0.2])
    lam = pbo.relative_rank_logit(is_perf, oos_perf)
    assert lam == pytest.approx(np.log((3 / 4) / (1 / 4)))
    oos_worst = np.array([0.5, -1.0, 0.2])
    assert pbo.relative_rank_logit(is_perf, oos_worst) == pytest.approx(np.log((1 / 4) / (3 / 4)))


def test_validation():
    with pytest.raises(ValueError):
        pbo.pbo_cscv(_noise(), n_splits=15)  # tek sayı
    with pytest.raises(ValueError):
        pbo.pbo_cscv(_noise(n_strat=1), n_splits=16)
    with pytest.raises(ValueError):
        pbo.pbo_cscv(_noise(n_obs=10), n_splits=16)
    bad = _noise()
    bad.iloc[5, 2] = np.nan
    with pytest.raises(ValueError):
        pbo.pbo_cscv(bad, n_splits=16)


# --- D-9: sayısal olarak sağlam Sharpe ---------------------------------------------------------


def test_d9_constant_return_strategy_has_zero_sharpe_not_huge():
    """Sabit getiri: varyans tam 0. Naif s2 - n*mean² yuvarlama artığı verir (1e-20 gibi) ve
    Sharpe'ı ~1e7'ye uçurup stratejiyi IS'de yapay 'en iyi' yapar. K-29: sıfır varyans -> 0."""
    m = _noise(n_obs=1600, n_strat=5, seed=1)
    m[5] = 0.001
    s1, m2, cnt, shift = pbo._block_stats(m.to_numpy(), 16)
    sr = pbo._sharpe(s1, m2, cnt, shift)
    assert np.all(sr[:, 5] == 0.0)


def test_d9_large_mean_small_variance_matches_direct_computation():
    """Büyük ortalama + küçük varyans: naif formülde yıkıcı sadeleşme."""
    rng = np.random.default_rng(2)
    x = 1e3 + rng.normal(0, 1e-4, (1600, 2))
    s1, m2, cnt, shift = pbo._block_stats(x, 16)
    combo = np.zeros(16)
    combo[:8] = 1.0
    sr = pbo._sharpe(combo @ s1, combo @ m2 + _between(combo, s1, cnt), combo @ cnt, shift)
    half = x[: 100 * 8]
    expected = half.mean(axis=0) / half.std(axis=0, ddof=1)
    np.testing.assert_allclose(sr, expected, rtol=1e-6)


def _between(combo, s1, cnt):
    return pbo._between_ss(combo[None, :], s1, cnt)[0]


def test_d9_shift_invariant_ranking():
    """Tüm getirilere sabit eklemek Sharpe'ı değiştirir ama varyansı DEĞİŞTİRMEMELİ."""
    m = _noise(n_obs=1600, n_strat=4, seed=5).to_numpy()
    s1, m2, cnt, _ = pbo._block_stats(m, 16)
    s1b, m2b, cntb, _ = pbo._block_stats(m + 50.0, 16)
    np.testing.assert_allclose(m2, m2b, rtol=1e-6)
