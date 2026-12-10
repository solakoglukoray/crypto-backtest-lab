"""G-14 çok sembollü portföy motoru (K-36): tek cüzdan, sembol başına izole marj.

Zamanlama: `targets[t, j]` t barının AÇILIŞINDA uygulanacak hedef maruziyettir (portföy
özsermayesinin oranı). Günlük kararlar `hourly_targets` ile ertesi günün 00:00 barına yerleşir;
yani lookahead yasağı (K-13) hedef matrisinin kurulumunda sağlanır.

Bar içi sıra (K-13 ile aynı): funding (işlemden önceki pozisyona, mark open × oran; cüzdandan ve
o sembolün izole marjından) -> işlem (hedef değiştiyse, gerçek barda; ücret + sembol slippage'ı
değişen notional üzerinden) -> mark high/low ile sembol başına likidasyon (K-11, K-19; kayıp yalnız
o sembolün marjı + likidasyon ücreti) -> segment sonu (delist / 72 saati aşan veri kopması):
pozisyon son barın kapanışında kapatılır -> kapanış değerlemesi -> iflas (özsermaye ≤ 0) durur.

Eksik 1h bar (segment içinde, ≤ 72 saat): fiyat önceki kapanışla doldurulur; o barda işlem ve
likidasyon kontrolü yapılmaz (hedef bir sonraki gerçek bara ertelenir), sayısı raporlanır.
Funding: pozisyon taşınan her barda son funding damgası en fazla 8 saat önce olmalı (K-12/K-26e);
değilse HATA (eksik funding sessizce sıfır sayılmaz).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from kripto_lab import config
from kripto_lab.backtest.engine import _fill, liquidation_price_from_margin
from kripto_lab.data import funding as fd

BPS = 1e-4
MAX_FILL_HOURS = 72
MAX_FUNDING_AGE_H = 8.0
LOW_SLIPPAGE_SYMBOLS = ("BTCUSDT", "ETHUSDT")
LEVERAGE = 3.0
TRADE_COLUMNS = ["time", "symbol", "price", "qty", "notional", "fee", "slippage", "reason"]


@dataclass(frozen=True)
class PortfolioCosts:
    fee_rate: float = config.TAKER_FEE
    slippage_bps: Mapping[str, float] = field(default_factory=dict)
    default_slippage_bps: float = 5.0
    mmr: float = config.MAINTENANCE_MARGIN_RATE
    liquidation_fee_rate: float = config.LIQUIDATION_FEE_RATE
    leverage: float = LEVERAGE

    def __post_init__(self) -> None:
        values = [self.fee_rate, self.default_slippage_bps, self.mmr, self.liquidation_fee_rate]
        values += list(self.slippage_bps.values())
        if not all(np.isfinite(v) and v >= 0 for v in values):
            raise ValueError(f"maliyetler sonlu ve negatif olmayan olmalı: {self}")
        if not 0 < self.leverage <= 3.0:
            raise ValueError(f"kaldıraç (0, 3] olmalı (K-06): {self.leverage}")
        if self.mmr >= 1.0 or self.liquidation_fee_rate > 1.0:
            raise ValueError(f"mmr < 1 ve likidasyon ücreti ≤ 1 olmalı: {self}")

    def slippage_for(self, symbol: str) -> float:
        return float(self.slippage_bps.get(symbol, self.default_slippage_bps))


def k36_costs() -> PortfolioCosts:
    """K-36: taker %0.05; slippage BTC/ETH 2 bp, diğerleri 5 bp; sembol kaldıracı 3."""
    return PortfolioCosts(
        fee_rate=config.TAKER_FEE,
        slippage_bps=dict.fromkeys(LOW_SLIPPAGE_SYMBOLS, 2.0),
        default_slippage_bps=5.0,
        leverage=LEVERAGE,
    )


# --- panel ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Panel:
    index: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    mark_open: np.ndarray
    mark_high: np.ndarray
    mark_low: np.ndarray
    real: np.ndarray  # gerçek fiyat barı var
    alive: np.ndarray  # bir segmentin içinde (doldurulmuş barlar dahil)
    seg_end: np.ndarray  # segmentin son barı (sonrasında veri yok / kopma)
    funding_rate: np.ndarray  # damgalı barlarda oran, diğerleri 0
    funding_times: dict[str, pd.DatetimeIndex]
    n_filled: dict[str, int]
    n_mark_filled: dict[str, int]


def _segments(present: np.ndarray, max_fill: int) -> np.ndarray:
    """Gerçek barlar arası ≤ max_fill eksik saat doldurulur; daha uzunu kopma."""
    alive = np.zeros(len(present), dtype=bool)
    pos = np.flatnonzero(present)
    if not len(pos):
        return alive
    breaks = np.flatnonzero(np.diff(pos) - 1 > max_fill)
    starts = np.r_[pos[0], pos[breaks + 1]]
    ends = np.r_[pos[breaks], pos[-1]]
    for s, e in zip(starts, ends, strict=True):
        alive[s : e + 1] = True
    return alive


def _fill_ohlc(
    df: pd.DataFrame | None, index: pd.DatetimeIndex, alive: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(open, high, low, close, gerçek_mi): segment içi eksik bar önceki kapanışla doldurulur."""
    n = len(index)
    if df is None or df.empty:
        nan = np.full(n, np.nan)
        return nan, nan.copy(), nan.copy(), nan.copy(), np.zeros(n, dtype=bool)
    r = df.reindex(index)[["open", "high", "low", "close"]]
    real = r["close"].notna().to_numpy()
    close = r["close"].ffill().to_numpy(float)
    o, h, lo = (np.where(real, r[c].to_numpy(float), close) for c in ("open", "high", "low"))
    o, h, lo, close = (np.where(alive, x, np.nan) for x in (o, h, lo, close))
    return o, h, lo, close, real


def build_panel(
    bars: Mapping[str, pd.DataFrame],
    marks: Mapping[str, pd.DataFrame],
    funding: Mapping[str, pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
    max_fill_hours: int = MAX_FILL_HOURS,
) -> Panel:
    """[start, end) saatlik ortak ızgara; semboller alfabetik."""
    index = pd.date_range(start, end, freq="1h", tz="UTC", inclusive="left")
    symbols = sorted(bars)
    shape = (len(index), len(symbols))
    arr = {k: np.full(shape, np.nan) for k in ("o", "h", "l", "c", "mo", "mh", "ml")}
    real = np.zeros(shape, dtype=bool)
    alive = np.zeros(shape, dtype=bool)
    f_rate = np.zeros(shape)
    times: dict[str, pd.DatetimeIndex] = {}
    n_filled: dict[str, int] = {}
    n_mark_filled: dict[str, int] = {}
    for j, s in enumerate(symbols):
        traded = _traded_bars(bars[s])
        present = traded["close"].reindex(index).notna().to_numpy()
        alive[:, j] = _segments(present, max_fill_hours)
        o, h, lo, c, rl = _fill_ohlc(traded, index, alive[:, j])
        real[:, j] = rl & alive[:, j]
        arr["o"][:, j], arr["h"][:, j], arr["l"][:, j], arr["c"][:, j] = o, h, lo, c
        n_filled[s] = int((alive[:, j] & ~real[:, j]).sum())
        mo, mh, ml, _, mreal = _fill_ohlc(marks.get(s), index, alive[:, j])
        _check_mark_gaps(s, alive[:, j], mreal, max_fill_hours)
        no_mark = alive[:, j] & np.isnan(mo)  # segment başında mark yoksa fiyat barı (sayılır)
        arr["mo"][:, j] = np.where(no_mark, o, mo)
        arr["mh"][:, j] = np.where(no_mark, h, mh)
        arr["ml"][:, j] = np.where(no_mark, lo, ml)
        n_mark_filled[s] = int((alive[:, j] & ~mreal).sum())
        times[s] = _place_funding(s, funding.get(s), index, f_rate[:, j])
    nxt = np.vstack([alive[1:], np.zeros((1, len(symbols)), dtype=bool)])
    seg_end = alive & ~nxt
    seg_end[-1, :] = False  # ızgaranın sonu delist değildir
    return Panel(
        index=index,
        symbols=symbols,
        open=arr["o"],
        high=arr["h"],
        low=arr["l"],
        close=arr["c"],
        mark_open=arr["mo"],
        mark_high=arr["mh"],
        mark_low=arr["ml"],
        real=real,
        alive=alive,
        seg_end=seg_end,
        funding_rate=f_rate,
        funding_times=times,
        n_filled=n_filled,
        n_mark_filled=n_mark_filled,
    )


def _longest_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max())


def _check_mark_gaps(symbol: str, alive: np.ndarray, mark_real: np.ndarray, max_fill: int) -> None:
    """Segment içinde mark eksikliği ≤ max_fill saat doldurulur; daha uzunu HATA (bayat mark ile
    likidasyon kontrolü tetiklenmez, funding bayat fiyatla hesaplanır)."""
    run = _longest_run(alive & ~mark_real)
    if run > max_fill:
        raise ValueError(
            f"{symbol}: segment içinde {run} saatlik mark price boşluğu (> {max_fill})"
        )


def _traded_bars(df: pd.DataFrame) -> pd.DataFrame:
    """K-37 (l): hacmi sıfır olan bar (delist sonrası / ticker yeniden kullanımı öncesi yer tutucu,
    donmuş fiyat) işlem görmemiştir -> eksik veri. `volume` sütunu yoksa tüm barlar geçerli."""
    if "volume" not in df.columns:
        return df
    return df[df["volume"] > 0]


def _place_funding(
    symbol: str, f: pd.DataFrame | None, index: pd.DatetimeIndex, out: np.ndarray
) -> pd.DatetimeIndex:
    if f is None or f.empty:
        return pd.DatetimeIndex([], tz="UTC")
    rates = f["funding_rate"].to_numpy(float)
    if not np.isfinite(rates).all():
        raise ValueError(f"{symbol}: funding oranında NaN/inf var")
    inside = (f.index >= index[0]) & (f.index <= index[-1])
    pos = index.get_indexer(f.index[inside])
    if (pos < 0).any():
        raise ValueError(f"{symbol}: tam saate denk gelmeyen funding damgası var")
    np.add.at(out, pos, rates[inside])
    return pd.DatetimeIndex(f.index)


def daily_closes(panel: Panel) -> pd.DataFrame:
    """d günü kapanışı = d 23:00 barının kapanışı (doldurulmuş olabilir); segment dışında NaN."""
    at = panel.index.hour == 23
    c = np.where(panel.alive, panel.close, np.nan)[at]
    return pd.DataFrame(c, index=panel.index[at].floor("D"), columns=panel.symbols)


def hourly_targets(daily: pd.DataFrame, panel: Panel) -> np.ndarray:
    """d kararı d+1 00:00 barından itibaren geçerli; segment dışında 0."""
    daily = daily.reindex(columns=panel.symbols, fill_value=0.0)
    placed = pd.DataFrame(daily.to_numpy(float), index=daily.index + pd.Timedelta(days=1))
    h = placed.reindex(panel.index).ffill().fillna(0.0).to_numpy()
    return np.where(panel.alive, h, 0.0)


# --- simülasyon ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class PortfolioResult:
    equity: pd.Series
    gross: pd.Series  # Σ|q × kapanış| / özsermaye
    n_held: pd.Series
    positions: np.ndarray  # bar sonu miktar (T×N)
    trades: pd.DataFrame
    n_trades: int
    n_liquidations: int
    fees: float
    slippage: float
    funding_paid: float
    funding_received: float
    liquidation_fees: float
    contributions: pd.Series  # sembol başına özsermaye katkısı (başlangıç sermayesi birimi)
    fees_by_symbol: pd.Series
    slippage_by_symbol: pd.Series
    bankrupt: bool
    bankrupt_at: pd.Timestamp | None


@dataclass
class _State:
    """Bar döngüsünün değişebilir iç durumu; yalnızca simulate_portfolio içinde yaşar."""

    wallet: float
    q: np.ndarray
    entry: np.ndarray
    margin: np.ndarray
    held: np.ndarray
    wdelta: np.ndarray  # sembol başına cüzdana yazılan değişim (katkı için)
    fee_by: np.ndarray
    slip_by: np.ndarray
    rows: list[tuple] = field(default_factory=list)
    f_paid: float = 0.0
    f_recv: float = 0.0
    liq_fees: float = 0.0
    n_liq: int = 0


def _resize(st: _State, j: int, q_new: float, price: float, lev: float) -> float:
    q_old = st.q[j]
    dq = q_new - q_old
    if dq == 0.0:
        return 0.0
    if q_new == 0.0:
        st.margin[j] = 0.0
    elif q_old == 0.0 or np.sign(q_new) == -np.sign(q_old):
        st.margin[j] = abs(q_new) * price / lev
    elif abs(q_new) > abs(q_old):
        st.margin[j] += abs(dq) * price / lev
    else:
        st.margin[j] *= abs(q_new) / abs(q_old)
    st.entry[j], realized = _fill(q_old, st.entry[j], q_new, price)
    st.wallet += realized
    st.wdelta[j] += realized
    st.q[j] = q_new
    return dq


def _charge(st: _State, j: int, notional: float, fee_rate: float, slip: float) -> tuple:
    fee, sl = notional * fee_rate, notional * slip
    st.wallet -= fee + sl
    st.wdelta[j] -= fee + sl
    st.fee_by[j] += fee
    st.slip_by[j] += sl
    return fee, sl


def _apply_funding(st: _State, rate: np.ndarray, mark_open: np.ndarray) -> None:
    pay = np.where(st.q != 0, st.q * np.nan_to_num(mark_open) * rate, 0.0)
    st.wallet -= pay.sum()
    st.margin -= pay
    st.wdelta -= pay
    st.f_paid += pay[pay > 0].sum()
    st.f_recv -= pay[pay < 0].sum()


def _liquidate(st: _State, j: int, m_high: float, m_low: float, costs: PortfolioCosts) -> tuple:
    side = 1 if st.q[j] > 0 else -1
    lp = liquidation_price_from_margin(st.entry[j], abs(st.q[j]), st.margin[j], side, costs.mmr)
    if not ((side > 0 and m_low <= lp) or (side < 0 and m_high >= lp)):
        return ()
    q_before = st.q[j]
    remaining = max(st.margin[j] + q_before * (lp - st.entry[j]), 0.0)
    liq_fee = costs.liquidation_fee_rate * remaining
    loss = min(st.margin[j] - remaining + liq_fee, max(st.wallet, 0.0))
    st.wallet -= loss
    st.wdelta[j] -= loss
    st.q[j], st.entry[j], st.margin[j] = 0.0, 0.0, 0.0
    st.n_liq += 1
    st.liq_fees += liq_fee
    return lp, q_before, liq_fee


def _bar(st: _State, panel: Panel, targets: np.ndarray, i: int, costs: PortfolioCosts,
         slip: np.ndarray, o: np.ndarray, c: np.ndarray) -> None:  # fmt: skip
    t = panel.index[i]
    if panel.funding_rate[i].any():
        _apply_funding(st, panel.funding_rate[i], panel.mark_open[i])
    want = np.flatnonzero((targets[i] != st.held) & panel.real[i])
    if len(want):
        eq_open = st.wallet + float(np.sum(st.q * (o[i] - st.entry)))
        for j in want:
            q_new = targets[i, j] * max(eq_open, 0.0) / o[i, j]
            dq = _resize(st, j, q_new, o[i, j], costs.leverage)
            st.held[j] = targets[i, j]
            if dq != 0.0:
                notional = abs(dq) * o[i, j]
                fee, sl = _charge(st, j, notional, costs.fee_rate, slip[j])
                st.rows.append((t, panel.symbols[j], o[i, j], dq, notional, fee, sl, "signal"))
    for j in np.flatnonzero((st.q != 0) & panel.real[i]):
        hit = _liquidate(st, j, panel.mark_high[i, j], panel.mark_low[i, j], costs)
        if hit:
            lp, q_before, lf = hit
            st.rows.append(
                (t, panel.symbols[j], lp, -q_before, abs(q_before) * lp, lf, 0.0, "liquidation")
            )
    for j in np.flatnonzero(panel.seg_end[i] & (st.q != 0)):  # delist / kopma: kapanışta kapat
        q_before = st.q[j]
        _resize(st, j, 0.0, c[i, j], costs.leverage)
        notional = abs(q_before) * c[i, j]
        fee, sl = _charge(st, j, notional, costs.fee_rate, slip[j])
        st.held[j] = 0.0
        st.rows.append((t, panel.symbols[j], c[i, j], -q_before, notional, fee, sl, "delist"))


def simulate_portfolio(
    panel: Panel, targets: np.ndarray, costs: PortfolioCosts, initial_equity: float = 1.0
) -> PortfolioResult:
    n_t, n_s = targets.shape
    if (n_t, n_s) != panel.close.shape:
        raise ValueError(f"hedef matrisi {targets.shape} != panel {panel.close.shape}")
    if not np.isfinite(targets).all():
        raise ValueError("hedef matrisinde NaN/inf var")
    slip = np.array([costs.slippage_for(s) for s in panel.symbols]) * BPS
    zeros = [np.zeros(n_s) for _ in range(7)]
    st = _State(initial_equity, *zeros)
    o, c = np.nan_to_num(panel.open), np.nan_to_num(panel.close)
    equity = np.zeros(n_t)
    gross = np.zeros(n_t)
    positions = np.zeros((n_t, n_s))
    bankrupt_at = None
    last = n_t - 1
    for i in range(n_t):
        _bar(st, panel, targets, i, costs, slip, o, c)
        equity[i] = st.wallet + float(np.sum(st.q * (c[i] - st.entry)))
        positions[i] = st.q
        if equity[i] <= 0.0:  # iflas: simülasyon durur
            bankrupt_at, last = panel.index[i], i
            equity[i:] = 0.0
            break
        gross[i] = float(np.sum(np.abs(st.q * c[i]))) / equity[i]
    _check_funding_coverage(panel, positions)
    contrib = st.wdelta + st.q * (c[last] - st.entry)
    trades = pd.DataFrame(st.rows, columns=TRADE_COLUMNS)
    idx = panel.index
    return PortfolioResult(
        equity=pd.Series(equity, index=idx, name="equity"),
        gross=pd.Series(gross, index=idx, name="gross"),
        n_held=pd.Series((positions != 0).sum(axis=1), index=idx, name="n_held"),
        positions=positions,
        trades=trades,
        n_trades=int((trades["reason"] == "signal").sum()),
        n_liquidations=st.n_liq,
        fees=float(st.fee_by.sum()),
        slippage=float(st.slip_by.sum()),
        funding_paid=float(st.f_paid),
        funding_received=float(st.f_recv),
        liquidation_fees=float(st.liq_fees),
        contributions=pd.Series(contrib, index=panel.symbols, name="contribution"),
        fees_by_symbol=pd.Series(st.fee_by, index=panel.symbols),
        slippage_by_symbol=pd.Series(st.slip_by, index=panel.symbols),
        bankrupt=bankrupt_at is not None,
        bankrupt_at=bankrupt_at,
    )


def _check_funding_coverage(panel: Panel, positions: np.ndarray) -> None:
    """Pozisyon taşınan (önceki bar sonunda q ≠ 0) barlarda funding eksiksiz olmalı: (1) son damga
    ≤ 8 saat önce ve son aralığa göre gecikmiş damga yok; (2) eksik damgalı boşluk
    (`funding.missing_per_gap`, değişken aralık dahil) pozisyonlu bir barı kapsamıyor. Aksi HATA."""
    held_into = np.vstack([np.zeros((1, positions.shape[1])), positions[:-1]]) != 0
    for j, s in enumerate(panel.symbols):
        rows = np.flatnonzero(held_into[:, j])
        if not len(rows):
            continue
        times = panel.index[rows]
        stamps = panel.funding_times[s]
        if stamps.empty:
            raise ValueError(f"{s}: pozisyon var ama funding verisi yok")
        _check_stamp_age(s, stamps, times)
        _check_stamp_gaps(s, stamps, times)


def _check_stamp_age(symbol: str, stamps: pd.DatetimeIndex, times: pd.DatetimeIndex) -> None:
    k = stamps.searchsorted(times, side="right") - 1
    if (k < 0).any():
        raise ValueError(f"{symbol}: pozisyon ilk funding damgasından önce ({times[k < 0][0]})")
    age = np.asarray((times - stamps[k]) / pd.Timedelta(hours=1), dtype=float)
    after_last = k == len(stamps) - 1
    late = (age > MAX_FUNDING_AGE_H) | (after_last & (fd.tail_missing(stamps, times) > 0))
    if late.any():
        raise ValueError(
            f"{symbol}: {int(late.sum())} pozisyonlu barda funding damgası gecikmiş/eksik "
            f"(ilk: {times[late][0]}); eksik funding sessizce sıfır sayılmaz"
        )


def _check_stamp_gaps(symbol: str, stamps: pd.DatetimeIndex, times: pd.DatetimeIndex) -> None:
    miss = fd.missing_per_gap(stamps)
    for k in np.flatnonzero(miss):
        # eksik damgaların beklenen anları boşluğa eşit aralıklı (saate yuvarlı); funding o ana
        # pozisyon taşınıyorsa ödenirdi -> yalnız o anlarda pozisyon varsa HATA
        step = (stamps[k] - stamps[k - 1]) / (miss[k] + 1)
        expected = pd.DatetimeIndex([stamps[k - 1] + step * (i + 1) for i in range(miss[k])])
        if times.isin(expected.round("1h")).any():
            raise ValueError(
                f"{symbol}: pozisyon varken {miss[k]} eksik funding damgası "
                f"({stamps[k - 1]} – {stamps[k]}); eksik funding sessizce sıfır sayılmaz"
            )
