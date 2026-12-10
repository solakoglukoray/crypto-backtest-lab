"""G-04 trend stratejisi adayları — K-28 ÖN KAYDI (docs/BEYIN.md). Listede olmayan varyasyon yok.

Ortak kurallar:
  * Günlük çubuk: günün son 1h barının kapanışı (00:00 UTC kapanış); eksik günler atlanır.
    d gününün kararı d'nin 23:00 barında üretilir, motor onu ertesi 00:00 açılışında uygular.
  * Volatility targeting: maruziyet = sinyal × (0.40 / vol30), |maruziyet| <= 3;
    vol30 = son 30 günlük basit günlük getirilerin std'si (ddof=1) × √365.25.
  * Bant: yön (işaret; 0 = flat) değişirse işlem; değişmezse |hedef − mevcut| / |mevcut| > 0.25
    ise işlem; "mevcut" = son uygulanan hedef.
  * Motor kaldıracı (izole marj ayarı) LEVERAGE = 3; motor pozisyonu = maruziyet / 3.

Aileler: A TSMOM (L ∈ {30, 60, 90, 180}), B Donchian (N ∈ {20, 55, 100}), C ensemble TSMOM
({20, 40, 80, 160}), D = C + funding filtresi (long iken 7 günlük yıllık funding > %30 ise long
yarıya), BH = vol-targeted buy-and-hold kıyası (sinyal +1). Her biri LS veya LF (long/flat).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kripto_lab.config import DAYS_PER_YEAR
from kripto_lab.data import funding as fd

TARGET_VOL = 0.40
VOL_WINDOW = 30
MAX_EXPOSURE = 3.0
LEVERAGE = 3.0
BAND = 0.25
ENSEMBLE_LOOKBACKS = (20, 40, 80, 160)
FUNDING_WINDOW = pd.Timedelta(days=7)
FUNDING_THRESHOLD = 0.30
FUNDING_CUT = 0.5
DAY = pd.Timedelta(days=1)

GRIDS: dict[str, tuple[int, ...]] = {"A": (30, 60, 90, 180), "B": (20, 55, 100)}
PARAMLESS = ("C", "D", "BH")


@dataclass(frozen=True)
class Spec:
    """Ön kayıtlı bir aday: aile, LF (long/flat) mi, parametre (A: L, B: N)."""

    family: str
    long_only: bool = False
    param: int | None = None

    def __post_init__(self) -> None:
        if self.family in GRIDS:
            if self.param not in GRIDS[self.family]:
                raise ValueError(f"{self.family} parametresi ön kayıtta yok: {self.param}")
        elif self.family in PARAMLESS:
            if self.param is not None:
                raise ValueError(f"{self.family} parametre almaz: {self.param}")
            if self.family == "BH" and self.long_only:
                raise ValueError("BH kıyası sabit +1 sinyaldir; LF varyantı yok")
        else:
            raise ValueError(f"bilinmeyen aile: {self.family}")

    @property
    def lookback(self) -> int:
        """A: L, B: N. Parametresiz ailelerde hata (D-22: `type: ignore` yerine)."""
        if self.param is None:
            raise ValueError(f"{self.family} ailesinin parametresi yok")
        return self.param

    @property
    def variant(self) -> str:
        return "LF" if self.long_only else "LS"

    @property
    def name(self) -> str:
        if self.family == "BH":
            return "VT_BH"
        base = f"{self.family}_{self.variant}"
        return base if self.param is None else f"{base}_{self.param}"


def preregistered_specs() -> list[Spec]:
    """Sembol başına 18 deneme (K-28): A 8 + B 6 + C 2 + D 2."""
    out = [Spec(f, lo, p) for f, grid in GRIDS.items() for lo in (False, True) for p in grid]
    out += [Spec(f, lo) for f in ("C", "D") for lo in (False, True)]
    return out


# --- günlük çubuklar ve göstergeler ----------------------------------------------------------


def daily_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """TAM günler (24 saatlik bar): kapanış = son barın kapanışı. Yalnızca serinin İLK ve SON
    günü eksik olabilir (atlanır); ortada eksik saat/gün varsa hata — lookback'ler satır
    saydığı için sessizce atlamak takvimi kaydırırdı."""
    if not bars.index.is_monotonic_increasing:
        raise ValueError("bars indeksi artan olmalı")
    day = bars.index.floor("D")
    g = bars.groupby(day)
    complete = (g.size() == 24).to_numpy()
    interior = complete.copy()
    interior[[0, -1]] = True
    if not interior.all():
        bad = g.size().index[~interior]
        raise ValueError(f"{len(bad)} gün seri ortasında eksik (ilk: {bad[0]:%Y-%m-%d})")
    days = g.size().index
    if len(days) > 1 and (days[1:] - days[:-1]).max() > DAY:
        raise ValueError("günlük seride tamamen eksik gün var")
    out = pd.DataFrame(
        {
            "close": g["close"].last(),
            "high": g["high"].max(),
            "low": g["low"].min(),
        }
    )
    return out[complete]


def tsmom_signal(close: pd.Series, lookback: int, long_only: bool) -> pd.Series:
    sig = np.sign(close / close.shift(lookback) - 1.0)
    return sig.clip(lower=0.0) if long_only else sig


def ensemble_signal(
    close: pd.Series, lookbacks: Sequence[int] = ENSEMBLE_LOOKBACKS, long_only: bool = False
) -> pd.Series:
    signs = pd.concat([tsmom_signal(close, lb, long_only=False) for lb in lookbacks], axis=1)
    sig = signs.mean(axis=1, skipna=False)
    return sig.clip(lower=0.0) if long_only else sig


def donchian_signal(daily: pd.DataFrame, n: int, long_only: bool) -> pd.Series:
    """Kapanış > önceki n günün en yükseği -> long; < önceki n//2 günün en düşüğü -> long'dan
    çık. LS'de simetrik short. Kırılım seviyeleri yalnızca ÖNCEKİ günlerden (bugün hariç)."""
    exit_n = n // 2
    close = daily["close"].to_numpy(float)
    hi_n = daily["high"].rolling(n).max().shift(1).to_numpy()
    lo_n = daily["low"].rolling(n).min().shift(1).to_numpy()
    hi_x = daily["high"].rolling(exit_n).max().shift(1).to_numpy()
    lo_x = daily["low"].rolling(exit_n).min().shift(1).to_numpy()
    out = np.full(len(close), np.nan)
    state = 0.0
    for i in range(len(close)):
        if np.isnan(hi_n[i]):
            continue
        exit_long = state > 0 and close[i] < lo_x[i]
        exit_short = state < 0 and close[i] > hi_x[i]
        if exit_long or exit_short:
            state = 0.0
        if state == 0.0:
            if close[i] > hi_n[i]:
                state = 1.0
            elif close[i] < lo_n[i] and not long_only:
                state = -1.0
        out[i] = state
    return pd.Series(out, index=daily.index)


def realized_vol(close: pd.Series, window: int = VOL_WINDOW) -> pd.Series:
    r = close.pct_change()
    return r.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(DAYS_PER_YEAR)


def vol_target(
    signal: pd.Series, vol: pd.Series, target_vol: float = TARGET_VOL, cap: float = MAX_EXPOSURE
) -> pd.Series:
    usable = vol.where(vol > 0)  # vol = 0 (bayat fiyat) -> NaN -> flat; maks. kaldıraç DEĞİL
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = signal * (target_vol / usable)
    return raw.clip(lower=-cap, upper=cap)


def apply_band(target: pd.Series, band: float = BAND) -> pd.Series:
    """K-28 bant kuralı. NaN hedef = flat (yön değişimi sayılır)."""
    t = target.fillna(0.0).to_numpy(float)
    out = np.empty(len(t))
    cur = 0.0
    for i, x in enumerate(t):
        if np.sign(x) != np.sign(cur) or (cur != 0.0 and abs(x - cur) / abs(cur) > band):
            cur = x
        out[i] = cur
    return pd.Series(out, index=target.index)


def missing_funding_stamps(funding: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """D-18: her kararın [karar − 7g, karar) penceresinde eksik funding damgası sayısı.

    Boşluk başına sayım `funding.missing_per_gap` ile: mutlak 8 saat kuralı + komşu aralıklardan
    uzun boşluk (K-12 değişken aralık; 4 saatlik sembolde tek eksik damga da sayılır). Pencereye
    değen boşluklar (pencereden önceki son damgadan ilk damgaya; son damgadan karar anına)
    dahildir; pencere sonrası damga yoksa son damgadan karar anına kadarki boşluk son aralığa
    göre sayılır.
    """
    ft = funding.index
    csum = np.r_[0, np.cumsum(fd.missing_per_gap(ft))]
    decision = days + DAY
    lo = ft.searchsorted(decision - FUNDING_WINDOW, side="left")
    hi = ft.searchsorted(decision, side="left")  # pencereden sonraki ilk damga (yoksa len)
    last = np.minimum(hi, len(ft) - 1)
    total = csum[last + 1] - csum[lo]  # boşluk indisleri lo..hi
    tail = hi >= len(ft)
    total = total + np.where(tail, fd.tail_missing(ft, decision), 0)
    return pd.Series(total.astype(int), index=days)


def funding_annualized_7d(
    funding: pd.DataFrame, days: pd.DatetimeIndex, max_missing: int = 0
) -> pd.Series:
    """d günü kararı (d + 1 gün 00:00) için [karar − 7g, karar) damgalarının funding toplamı ×
    365.25/7. Karar anındaki damga dahil DEĞİL. Pencere veri başından önceye taşarsa NaN.

    D-18: NaN funding oranı HATA (cumsum'u zehirleyip filtreyi sessizce kapatırdı); pencerede
    `max_missing`'den fazla eksik damga varsa HATA (bkz. `missing_funding_stamps`).
    """
    rates = funding["funding_rate"].to_numpy(float)
    if not np.isfinite(rates).all():
        bad = funding.index[~np.isfinite(rates)]
        raise ValueError(f"funding oranında {len(bad)} NaN/inf var (ilk: {bad[0]})")
    ft = funding.index
    decision = days + DAY
    covered = (decision - FUNDING_WINDOW) >= ft[0]
    missing = missing_funding_stamps(funding, days).to_numpy()
    over = covered & (missing > max_missing)
    if over.any():
        first = days[over][0]
        raise ValueError(
            f"{int(over.sum())} karar penceresinde eksik funding damgası > {max_missing} "
            f"(ilk karar günü {first:%Y-%m-%d}: {int(missing[over][0])} eksik)"
        )
    csum = np.r_[0.0, np.cumsum(rates)]
    hi = ft.searchsorted(decision, side="left")
    lo = ft.searchsorted(decision - FUNDING_WINDOW, side="left")
    total = csum[hi] - csum[lo]
    ann = np.where(covered, total * DAYS_PER_YEAR / FUNDING_WINDOW.days, np.nan)
    return pd.Series(ann, index=days)


def funding_filter(
    exposure: pd.Series, funding_ann: pd.Series, threshold: float = FUNDING_THRESHOLD
) -> pd.Series:
    """Long iken yıllık funding eşiği AŞARSA (>) long maruziyet yarıya; short'a dokunmaz.
    D-18: long maruziyet varken funding tanımsızsa (NaN) HATA — filtre sessizce kapanmaz."""
    undefined = (exposure > 0) & funding_ann.isna()
    if undefined.any():
        raise ValueError(
            f"{int(undefined.sum())} long günde 7 günlük funding tanımsız "
            f"(ilk: {undefined.index[undefined.to_numpy()][0]})"
        )
    hit = (exposure > 0) & (funding_ann > threshold)
    return exposure.where(~hit, exposure * FUNDING_CUT)


# --- uçtan uca ---------------------------------------------------------------------------------


def daily_exposure(
    bars: pd.DataFrame, spec: Spec, funding: pd.DataFrame | None = None
) -> pd.Series:
    """Günlük hedef maruziyet (bant uygulanmış, [-3, 3])."""
    d = daily_bars(bars)
    close = d["close"]
    if spec.family == "A":
        sig = tsmom_signal(close, spec.lookback, spec.long_only)
    elif spec.family == "B":
        sig = donchian_signal(d, spec.lookback, spec.long_only)
    elif spec.family in ("C", "D"):
        sig = ensemble_signal(close, long_only=spec.long_only)
    else:  # BH
        sig = pd.Series(1.0, index=d.index)
    exposure = vol_target(sig, realized_vol(close))
    if spec.family == "D":
        if funding is None or funding.empty:
            raise ValueError("D ailesi funding verisi gerektirir")
        exposure = funding_filter(exposure, funding_annualized_7d(funding, d.index))
    return apply_band(exposure)


def positions(bars: pd.DataFrame, spec: Spec, funding: pd.DataFrame | None = None) -> pd.Series:
    """Motor pozisyonu (maruziyet / LEVERAGE), d gününün 23:00 barından itibaren geçerli."""
    exp = daily_exposure(bars, spec, funding)
    at_close = pd.Series(exp.to_numpy() / LEVERAGE, index=exp.index + pd.Timedelta(hours=23))
    return at_close.reindex(bars.index).ffill().fillna(0.0).rename("position")


def portfolio_equity(sleeves: Sequence[pd.Series]) -> pd.Series:
    """Ayrı alt hesapların (her biri kendi başlangıç sermayesiyle) özsermaye toplamı."""
    first = sleeves[0].index
    if any(not s.index.equals(first) for s in sleeves[1:]):
        raise ValueError("alt hesapların zaman indeksleri birebir aynı olmalı")
    return pd.concat(sleeves, axis=1).sum(axis=1).rename("equity")
