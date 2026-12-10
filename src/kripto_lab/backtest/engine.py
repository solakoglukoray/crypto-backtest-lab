"""G-02 backtest motoru (tek sembol, USDT-M perpetual, izole marjin).

Zamanlama sözleşmesi (LOOKAHEAD YASAK):
  * `position[t]` t barının KAPANIŞINDA bilinen hedef pozisyondur ([-1, 1]).
  * Bu hedef en erken t+1 barının AÇILIŞINDA işleme girer.
  * t barının özsermayesi yalnızca <= t verisine ve <= t-1 pozisyonlarına bağlıdır.

Bar içi sıra (her bar i):
  1. Funding: damgası i barına düşen funding, işlemden ÖNCEKİ pozisyona uygulanır
     (ödeme = Q * mark_open * oran; long pozitif oranda öder). Ödeme cüzdandan VE izole
     marjdan düşülür (tahsilat eklenir); likidasyon fiyatı güncel marja göre değişir (D-3).
     Aralık sabit değildir (K-12); veri boşluğuna düşen damga hata verir (D-5).
  2. İşlem: hedef değiştiyse i açılışında (last price) yeni hedefe gidilir;
     ücret + slippage değişen notional üzerinden (turnover). Hedef değişmedikçe
     yeniden dengeleme yapılmaz (K-14).
  3. Likidasyon: MARK high/low (K-11) güncel marja göre hesaplanan likidasyon fiyatına
     değerse pozisyon kapanır; kayıp = marj - kalan marj + likidasyon ücreti (D-4);
     aynı hedef sürerken yeniden girilmez.
  4. Kapanışta piyasa değerlemesi (last close).
  5. İflas (D-14): kapanış özsermayesi <= 0 ise simülasyon DURUR; pozisyon kapatılır,
     kalan barlarda özsermaye 0, `bankrupt` / `bankrupt_at` raporlanır.

Maliyet/marj parametreleri tek bir `CostModel` nesnesindedir (D-11).

Vektörel kısımlar (hizalama, funding eşleme, metrikler) pandas/numpy ile; marjin ve
likidasyon yol-bağımlı olduğundan durum bar döngüsüyle izlenir (K-13).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd

from kripto_lab import config
from kripto_lab.backtest import metrics as mx
from kripto_lab.backtest import trials

MAX_LEVERAGE = 3.0  # K-06
BPS = 1e-4
BAR = pd.Timedelta(hours=1)
MAX_FUNDING_GAP = pd.Timedelta(hours=8)  # izin verilen en uzun funding aralığı (K-12)
LEDGER_COLUMNS = ("exposure", "fee", "slippage", "funding", "liquidation_fee")


@dataclass(frozen=True)
class CostModel:
    """İşlem maliyeti ve izole marj parametreleri (D-11). Varsayılanlar config'ten (K-05, D-4)."""

    fee_rate: float = config.TAKER_FEE
    slippage_bps: float = config.SLIPPAGE_BPS
    mmr: float = config.MAINTENANCE_MARGIN_RATE
    liquidation_fee_rate: float = config.LIQUIDATION_FEE_RATE

    def __post_init__(self) -> None:
        values = (self.fee_rate, self.slippage_bps, self.mmr, self.liquidation_fee_rate)
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"maliyet parametreleri sonlu olmalı: {self}")
        if self.fee_rate < 0 or self.slippage_bps < 0:
            raise ValueError(f"ücret/slippage negatif olamaz: {self}")
        if not 0.0 <= self.mmr < 1.0:
            raise ValueError(f"bakım marjı oranı [0, 1) olmalı: {self.mmr}")
        if not 0.0 <= self.liquidation_fee_rate <= 1.0:
            raise ValueError(f"liquidation_fee_rate [0, 1] olmalı: {self.liquidation_fee_rate}")


class SimMetrics(mx.Metrics):
    n_trades: int
    n_liquidations: int
    avg_holding_hours: float
    time_in_market: float
    fees_paid: float
    slippage_paid: float
    funding_paid: float
    liquidation_fees_paid: float
    bankrupt: bool
    bankrupt_at: str | None


class Benchmarks(TypedDict, total=False):
    buy_and_hold: mx.Metrics
    perp_buy_and_hold: SimMetrics


@dataclass(frozen=True)
class SimResult:
    equity: pd.Series
    ledger: pd.DataFrame  # bar başına: LEDGER_COLUMNS + liquidated
    trades: pd.DataFrame
    n_trades: int
    n_liquidations: int
    leverage: float
    bankrupt: bool = False
    bankrupt_at: pd.Timestamp | None = None


@dataclass(frozen=True)
class BacktestReport:
    sim: SimResult
    metrics: SimMetrics
    benchmarks: Benchmarks  # K-15; walk-forward eğitiminde boş
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Book:
    """Bar döngüsünün değişebilir iç durumu; yalnızca simulate() içinde yaşar."""

    wallet: float
    q: float = 0.0
    entry: float = 0.0
    margin: float = 0.0
    held: float = 0.0


def liquidation_price(entry: float, side: int, leverage: float, mmr: float) -> float:
    """Açılıştaki izole marj (notional / kaldıraç) için likidasyon fiyatı.

    long:  EP/L + (MP - EP) = mmr * MP  ->  MP = EP (1 - 1/L) / (1 - mmr)
    short: EP/L + (EP - MP) = mmr * MP  ->  MP = EP (1 + 1/L) / (1 + mmr)
    """
    return liquidation_price_from_margin(entry, 1.0, entry / leverage, side, mmr)


def liquidation_price_from_margin(
    entry: float, qty: float, margin: float, side: int, mmr: float
) -> float:
    """Güncel izole marja göre likidasyon fiyatı (D-3).

    long:  M + Q (MP - EP) = mmr Q MP  ->  MP = (EP - M/Q) / (1 - mmr)
    short: M + Q (EP - MP) = mmr Q MP  ->  MP = (EP + M/Q) / (1 + mmr)
    """
    per_unit = margin / qty
    if side > 0:
        return (entry - per_unit) / (1.0 - mmr)
    return (entry + per_unit) / (1.0 + mmr)


def _validate(
    bars: pd.DataFrame, mark: pd.DataFrame, position: pd.Series, leverage: float
) -> tuple[np.ndarray, pd.DataFrame]:
    if not 0 < leverage <= MAX_LEVERAGE:
        raise ValueError(f"kaldıraç (0, {MAX_LEVERAGE}] aralığında olmalı (K-06): {leverage}")
    if len(bars) < 2:
        raise ValueError("en az 2 bar gerekli")
    if not position.index.equals(bars.index):
        raise ValueError("position indeksi bars indeksiyle birebir aynı olmalı")
    if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
        raise ValueError("bars indeksi artan ve tekil olmalı")
    prices = bars[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not (np.isfinite(prices).all() and (prices > 0).all()):
        raise ValueError("bars içinde NaN/sıfır/negatif fiyat var")
    raw = position.to_numpy(dtype=float)
    nan = np.isnan(raw)
    first_valid = int(np.argmax(~nan)) if (~nan).any() else len(raw)
    if nan[first_valid:].any():
        raise ValueError("pozisyonda ısınma sonrası NaN var (yalnızca baştaki NaN = flat)")
    pos = np.where(nan, 0.0, raw)
    if np.any(np.abs(pos) > 1.0 + 1e-12):
        raise ValueError("pozisyon [-1, 1] aralığında olmalı")
    m = mark.reindex(bars.index)[["open", "high", "low"]]
    if m.isna().any().any():
        missing = int(m.isna().any(axis=1).sum())
        raise ValueError(f"{missing} barda mark price eksik (K-11: likidasyon mark ile)")
    if not (m.to_numpy(dtype=float) > 0).all():
        raise ValueError("mark price içinde sıfır/negatif fiyat var")
    return pos, m


def _funding_per_bar(funding: pd.DataFrame | None, index: pd.DatetimeIndex) -> np.ndarray:
    out = np.zeros(len(index))
    if funding is None or funding.empty:
        return out
    ft = funding.index
    if ft.min() > index[0] + MAX_FUNDING_GAP or ft.max() < index[-1] - MAX_FUNDING_GAP:
        raise ValueError(
            f"funding verisi backtest dönemini kapsamıyor: funding {ft.min()}–{ft.max()}, "
            f"bars {index[0]}–{index[-1]}"
        )
    inside = (ft >= index[0]) & (ft < index[-1] + BAR)
    stamps = ft[inside]
    pos = index.searchsorted(stamps, side="right") - 1
    in_gap = (stamps - index[pos]) >= BAR
    if in_gap.any():
        raise ValueError(
            f"{int(in_gap.sum())} funding damgası veri boşluğuna düşüyor "
            f"(ilk: {stamps[in_gap][0]}); önceki bara yazılmaz (D-5)"
        )
    near = ft[(ft >= index[0] - MAX_FUNDING_GAP) & (ft <= index[-1] + MAX_FUNDING_GAP)]
    if len(near) > 1:
        widest = (near[1:] - near[:-1]).max()
        if widest > MAX_FUNDING_GAP:
            raise ValueError(
                f"funding verisinde {widest} süreli iç boşluk var (> {MAX_FUNDING_GAP}); "
                "eksik funding sessizce sıfır sayılmaz (K-12)"
            )
    np.add.at(out, pos, funding["funding_rate"].to_numpy(dtype=float)[inside])
    return out


def _fill(q: float, entry: float, q_new: float, price: float) -> tuple[float, float]:
    """(yeni giriş fiyatı, gerçekleşen PnL)."""
    if q == 0 or np.sign(q_new) == -np.sign(q):
        realized = q * (price - entry) if q != 0 else 0.0
        return (price if q_new != 0 else 0.0), realized
    if abs(q_new) >= abs(q):
        return (q * entry + (q_new - q) * price) / q_new, 0.0
    realized = (q - q_new) * (price - entry)
    return (entry if q_new != 0 else 0.0), realized


def _rebalance(b: _Book, target: float, price: float, leverage: float) -> float:
    """Hedefe git; izole marjı güncelle; gerçekleşen PnL'yi cüzdana yaz. Değişen miktar döner."""
    eq_open = b.wallet + b.q * (price - b.entry)
    q_new = target * max(eq_open, 0.0) / price
    dq = q_new - b.q
    if dq == 0.0:
        return 0.0
    if q_new == 0.0:
        b.margin = 0.0
    elif b.q == 0.0 or np.sign(q_new) == -np.sign(b.q):
        b.margin = abs(q_new) * price / leverage
    elif abs(q_new) > abs(b.q):
        b.margin += abs(dq) * price / leverage
    else:
        b.margin *= abs(q_new) / abs(b.q)
    b.entry, realized = _fill(b.q, b.entry, q_new, price)
    b.wallet += realized
    b.q = q_new
    return dq


def _liquidate_if_hit(
    b: _Book, mark_high: float, mark_low: float, mmr: float, fee_rate: float
) -> tuple[float, float] | None:
    """Mark high/low güncel likidasyon fiyatına değdiyse kapatır: (likidasyon fiyatı, ücret)."""
    side = 1 if b.q > 0 else -1
    lp = liquidation_price_from_margin(b.entry, abs(b.q), b.margin, side, mmr)
    if not ((side > 0 and mark_low <= lp) or (side < 0 and mark_high >= lp)):
        return None
    remaining = max(b.margin + b.q * (lp - b.entry), 0.0)
    liq_fee = fee_rate * remaining
    loss = b.margin - remaining + liq_fee
    b.wallet -= min(loss, max(b.wallet, 0.0))
    b.q, b.entry, b.margin = 0.0, 0.0, 0.0
    return lp, liq_fee


def simulate(
    bars: pd.DataFrame,
    mark: pd.DataFrame,
    position: pd.Series,
    leverage: float = 1.0,
    funding: pd.DataFrame | None = None,
    costs: CostModel | None = None,
    initial_equity: float = 1.0,
) -> SimResult:
    costs = costs or CostModel()
    pos, m = _validate(bars, mark, position, leverage)
    n = len(bars)
    o, c = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
    m_open, m_high, m_low = (m[k].to_numpy(float) for k in ("open", "high", "low"))
    target = np.r_[0.0, pos[:-1]] * leverage  # t kapanışı -> t+1 açılışı
    f_rate = _funding_per_bar(funding, bars.index)
    cols = {k: np.zeros(n) for k in LEDGER_COLUMNS}
    liq = np.zeros(n, dtype=bool)
    equity = np.empty(n)
    trade_rows: list[tuple] = []
    bankrupt_at: pd.Timestamp | None = None

    b = _Book(wallet=initial_equity)
    for i in range(n):
        if b.q != 0.0 and f_rate[i] != 0.0:
            pay = b.q * m_open[i] * f_rate[i]
            b.wallet -= pay
            b.margin -= pay
            cols["funding"][i] = pay
        if target[i] != b.held:
            dq = _rebalance(b, target[i], o[i], leverage)
            if dq != 0.0:
                notional = abs(dq) * o[i]
                fee, slip = notional * costs.fee_rate, notional * costs.slippage_bps * BPS
                cols["fee"][i], cols["slippage"][i] = fee, slip
                b.wallet -= fee + slip
                # İzole marj cüzdanı aşamaz (ücret marj kurulduktan sonra cüzdandan düşer);
                # aksi halde likidasyon özsermayeyi sıfırın altına iter.
                b.margin = min(b.margin, max(b.wallet, 0.0)) if b.q != 0.0 else 0.0
                trade_rows.append((bars.index[i], o[i], dq, notional, fee, slip, "signal"))
            b.held = target[i]
        if b.q != 0.0:
            q_before = b.q
            hit = _liquidate_if_hit(b, m_high[i], m_low[i], costs.mmr, costs.liquidation_fee_rate)
            if hit is not None:
                lp, cols["liquidation_fee"][i] = hit
                liq[i] = True
                row = (bars.index[i], lp, -q_before, abs(q_before) * lp, 0.0, 0.0, "liquidation")
                trade_rows.append(row)
        cols["exposure"][i] = b.held if b.q != 0.0 else 0.0
        equity[i] = b.wallet + b.q * (c[i] - b.entry)
        if equity[i] <= 0.0:  # D-14: iflas -> simülasyon durur, kalan barlar 0
            bankrupt_at = bars.index[i]
            equity[i:] = 0.0
            cols["exposure"][i] = 0.0
            break
    sim = _assemble(bars.index, equity, cols, liq, trade_rows, leverage)
    if bankrupt_at is None:
        return sim
    return dataclasses.replace(sim, bankrupt=True, bankrupt_at=bankrupt_at)


def _assemble(
    index: pd.DatetimeIndex,
    equity: np.ndarray,
    cols: dict[str, np.ndarray],
    liq: np.ndarray,
    trade_rows: list[tuple],
    leverage: float,
) -> SimResult:
    if not np.isfinite(equity).all():
        raise RuntimeError("simülasyon sonlu olmayan özsermaye üretti")
    ledger = pd.DataFrame({**cols, "liquidated": liq}, index=index)
    trades = pd.DataFrame(
        trade_rows, columns=["time", "price", "qty", "notional", "fee", "slippage", "reason"]
    ).set_index("time")
    return SimResult(
        equity=pd.Series(equity, index=index, name="equity"),
        ledger=ledger,
        trades=trades,
        n_trades=int((trades["reason"] == "signal").sum()),
        n_liquidations=int(liq.sum()),
        leverage=leverage,
    )


def buy_and_hold_equity(bars: pd.DataFrame) -> pd.Series:
    """1x spot benzeri buy-and-hold: bar 1 açılışında alır; maliyetsiz, funding'siz (K-15)."""
    entry = bars["open"].iloc[1]
    eq = bars["close"] / entry
    eq.iloc[0] = 1.0
    return eq.rename("buy_and_hold")


def sim_metrics(sim: SimResult, initial: float = 1.0) -> SimMetrics:
    avg_hold_h, in_market = mx.holding_stats(sim.ledger["exposure"])
    return SimMetrics(
        **mx.compute(sim.equity, initial=initial),
        n_trades=sim.n_trades,
        n_liquidations=sim.n_liquidations,
        avg_holding_hours=avg_hold_h,
        time_in_market=in_market,
        fees_paid=float(sim.ledger["fee"].sum()),
        slippage_paid=float(sim.ledger["slippage"].sum()),
        funding_paid=float(sim.ledger["funding"].sum()),
        liquidation_fees_paid=float(sim.ledger["liquidation_fee"].sum()),
        bankrupt=sim.bankrupt,
        bankrupt_at=None if sim.bankrupt_at is None else str(sim.bankrupt_at),
    )


@dataclass(frozen=True)
class BacktestConfig:
    """run_backtest ayarları (D-22). Veri (bars/mark/pozisyon/funding) ayrı verilir."""

    symbol: str
    strategy: str
    params: dict[str, Any] = field(default_factory=dict)
    leverage: float = 1.0
    kind: str = "backtest"
    log_trial: bool = True
    allow_no_funding: bool = False
    trials_path: Path | None = None
    initial_equity: float = 1.0
    with_benchmarks: bool = True
    costs: CostModel = field(default_factory=CostModel)

    def __post_init__(self) -> None:
        if not self.symbol or not self.strategy or not self.kind:
            raise ValueError(f"symbol/strategy/kind boş olamaz: {self}")
        if not (math.isfinite(self.initial_equity) and self.initial_equity > 0):
            raise ValueError(f"initial_equity pozitif olmalı: {self.initial_equity}")


def run_backtest(
    bars: pd.DataFrame,
    mark: pd.DataFrame,
    position: pd.Series,
    cfg: BacktestConfig,
    *,
    funding: pd.DataFrame | None = None,
) -> BacktestReport:
    """simulate + metrikler + iki buy-and-hold kıyası (K-15) + K-09 deneme defteri kaydı."""
    if (funding is None or funding.empty) and not cfg.allow_no_funding:
        raise ValueError(
            "funding verisi yok; bilerek funding'siz çalıştırmak için allow_no_funding=True"
        )
    params = dict(cfg.params)
    sim = simulate(bars, mark, position, cfg.leverage, funding, cfg.costs, cfg.initial_equity)
    met = sim_metrics(sim, cfg.initial_equity)
    benchmarks: Benchmarks = {}
    if cfg.with_benchmarks:  # walk-forward eğitiminde kapatılır (seçimde kullanılmaz, maliyeti 2x)
        ones = pd.Series(1.0, index=bars.index)
        perp = simulate(bars, mark, ones, 1.0, funding, cfg.costs, cfg.initial_equity)
        benchmarks = {
            "buy_and_hold": mx.compute(buy_and_hold_equity(bars), initial=1.0),
            "perp_buy_and_hold": sim_metrics(perp, cfg.initial_equity),
        }
    if cfg.log_trial:
        trials.append_trial(
            {
                "kind": cfg.kind,
                "strategy": cfg.strategy,
                "symbol": cfg.symbol,
                "params": params,
                "data_start": bars.index[0].isoformat(),
                "data_end": bars.index[-1].isoformat(),
                "n_bars": len(bars),
                "leverage": cfg.leverage,
                "sharpe": met["sharpe"],
                "max_drawdown": met["max_drawdown"],
                "n_trades": met["n_trades"],
                "total_return": met["total_return"],
                "cagr": met["cagr"],
                "calmar": met["calmar"],
                "bankrupt": met["bankrupt"],
            },
            cfg.trials_path or config.TRIALS_PATH,
        )
    return BacktestReport(sim=sim, metrics=met, benchmarks=benchmarks, params=params)
