"""G-14 evren seçimi (K-36 ön kaydı).

Her ayın ilk günü 00:00 UTC'de, son 30 günün ([seçim − 30g, seçim)) toplam USDT hacmine göre en
büyük `top_n` sembol. Yalnızca seçim anından ÖNCEKİ günlük mumlar kullanılır (gün d'nin mumu d
00:00'da açılır, d+1 00:00'da kapanır; d < seçim -> mum seçimden önce kapanmış). Uygunluk: seçim
anında en az `min_history_days` günlük kesintisiz geçmiş; `gap_days` günü aşan veri kesintisi
yeni listeleme sayılır (yaş yeniden başlar).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from kripto_lab import config

TOP_N = 20
MIN_HISTORY_DAYS = 180
VOLUME_DAYS = 30
GAP_DAYS = 3
DAY = pd.Timedelta(days=1)

# K-36 sabit hariç listesi: stablecoin / fiat sabitli ve endeks kontratları.
STABLE_OR_FIAT = (
    "USDCUSDT",
    "USTCUSDT",
    "USDPUSDT",
    "TUSDUSDT",
    "BUSDUSDT",
    "FDUSDUSDT",
    "DAIUSDT",
    "USDEUSDT",
    "USDBRLUSDT",
    "EURUSDT",
)
INDEX_CONTRACTS = ("BTCDOMUSDT", "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT")
EXCLUDED = frozenset(STABLE_OR_FIAT + INDEX_CONTRACTS)


def eligible_names(names: Iterable[str]) -> list[str]:
    """USDT kotlu perpetual'lar; delivery (alt çizgili), SETTLED, K-36 hariç listesi ve ASCII dışı
    adlar (K-37 j) dışarıda."""
    out = [
        n
        for n in names
        if n.isascii()
        and n.endswith("USDT")
        and "_" not in n
        and "SETTLED" not in n
        and n not in EXCLUDED
    ]
    return sorted(set(out))


def month_starts(first: str, last: str) -> list[pd.Timestamp]:
    """[first, last] aralığındaki ay başları (UTC). Holdout'a (K-08) değen seçim reddedilir."""
    ds = pd.date_range(first, last, freq="MS", tz="UTC")
    if len(ds) and ds[-1] >= config.HOLDOUT_START:
        raise ValueError(f"seçim tarihi holdout dönemine giriyor: {ds[-1]} (K-08)")
    return list(ds)


def listing_start(qv: pd.Series, gap_days: int = GAP_DAYS) -> pd.Series:
    """Her gün için sembolün içinde bulunduğu kesintisiz segmentin ilk günü (veri yoksa NaT).
    Ardışık iki veri günü arasında `gap_days`'i aşan boşluk yeni segment başlatır."""
    seen = qv.dropna().index
    out = pd.Series(pd.NaT, index=qv.index, dtype="datetime64[ns, UTC]")
    if seen.empty:
        return out
    new_seg = np.r_[True, (seen[1:] - seen[:-1]) > (gap_days + 1) * DAY]
    seg_first = pd.Series(seen.where(new_seg), index=seen).ffill()
    out.loc[seen] = seg_first.to_numpy()
    return out


def select_universe(
    daily_quote_volume: pd.DataFrame,
    dates: Sequence[pd.Timestamp],
    top_n: int = TOP_N,
    min_history_days: int = MIN_HISTORY_DAYS,
    volume_days: int = VOLUME_DAYS,
    gap_days: int = GAP_DAYS,
) -> dict[pd.Timestamp, list[str]]:
    """{seçim tarihi: hacme göre azalan sırada sembol listesi}.

    `daily_quote_volume`: satır = günlük mum açılış günü (UTC), sütun = sembol, NaN = veri yok.
    """
    # K-37 (l): sıfır hacimli gün (yer tutucu mum) eksik veri sayılır
    qv = daily_quote_volume.where(daily_quote_volume > 0).sort_index()
    if len(qv.index) and qv.index.max() >= config.HOLDOUT_START:
        raise ValueError(
            "hacim panelinde holdout dönemi satırı var (K-08); yükleyici kilidi delinmiş"
        )
    starts = {c: listing_start(qv[c], gap_days) for c in qv.columns}
    out: dict[pd.Timestamp, list[str]] = {}
    for d in dates:
        past = qv[qv.index < d]  # yalnızca seçimden önce kapanmış mumlar
        if past.empty:
            out[d] = []
            continue
        window = past[past.index >= d - volume_days * DAY]
        last_day = past.index[-1]
        scores: dict[str, float] = {}
        for c in qv.columns:
            col = window[c]
            if col.notna().sum() == 0 or pd.isna(past[c].iloc[-1]):
                continue  # son gün verisi yok: aktif değil (delist / kopma)
            seg = starts[c].loc[last_day]
            if pd.isna(seg) or (d - seg) < min_history_days * DAY:
                continue
            scores[c] = float(col.sum())
        ranked = sorted(scores, key=lambda c: (-scores[c], c))
        out[d] = ranked[:top_n]
    return out


def members_matrix(
    selections: Mapping[pd.Timestamp, list[str]], days: pd.DatetimeIndex, symbols: list[str]
) -> pd.DataFrame:
    """Satır d: sembol d+1 00:00'da geçerli evrende mi (d+1'in ayının başındaki seçim, K-36).
    İlk ve son seçim arasında bir ayın seçimi yoksa HATA (o ay sessizce flat geçmesin)."""
    nxt = days + pd.Timedelta(days=1)
    eff = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, 1, tz="UTC") for t in nxt])
    first = min(selections) if selections else None
    last = max(selections) if selections else None
    m = pd.DataFrame(False, index=days, columns=symbols)
    for d in sorted(set(eff)):
        if first is None or d < first or d > last:
            continue  # ilk seçimden önce / son seçimden (holdout) sonra evren yok
        if d not in selections:
            raise ValueError(f"{d:%Y-%m} için evren seçimi yok")
        m.loc[eff == d, selections[d]] = True
    return m
