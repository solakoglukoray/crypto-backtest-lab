"""G-03 walk-forward çerçevesi (rolling, embargo'lu).

Her pencere:
  * Eğitim [test_start - train_months, test_start - embargo): ızgaradaki her kombinasyon
    backtest edilir (her biri K-09 deneme defterine `wf_train` olarak yazılır), eğitim
    Sharpe'ı en yüksek olan seçilir (eşitlikte ızgara sırası).
  * Test [test_start, test_end): yalnızca seçilen parametreyle pozisyon üretilir.
Test pencereleri uç uca eklenir; birleşik pozisyon serisi TEK bir simülasyonla (geçişlerde
gerçekçi işlem maliyetiyle) koşulur -> örneklem dışı (OOS) özsermaye eğrisi (`wf_oos`).

Lookahead: strateji fonksiyonu yalnızca pencere sonundan ÖNCEKİ veriyi görür
(`bars.index < train_end` veya `< test_end`); geriye bakan göstergeler için pencere başından
önceki geçmiş kullanılabilir (geçmiş veri meşrudur).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from kripto_lab.backtest.engine import BacktestConfig, BacktestReport, run_backtest
from kripto_lab.backtest.metrics import aggregate_daily, period_returns
from kripto_lab.config import DAYS_PER_YEAR

StrategyFn = Callable[[pd.DataFrame, dict], pd.Series]
FUNDING_PAD = pd.Timedelta(hours=8)


@dataclass(frozen=True)
class WFConfig:
    train_months: int = 24
    test_months: int = 6
    step_months: int = 6
    embargo: pd.Timedelta = field(default_factory=lambda: pd.Timedelta(days=7))


@dataclass(frozen=True)
class Window:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass(frozen=True)
class WFResult:
    windows: pd.DataFrame  # pencere başına tarihler, seçilen parametreler, eğitim/test Sharpe
    oos: BacktestReport
    oos_equity: pd.Series
    oos_returns: pd.Series
    oos_positions: pd.Series
    stability: dict


def make_windows(start: pd.Timestamp, end: pd.Timestamp, cfg: WFConfig) -> list[Window]:
    """[start, end) aralığında rolling pencereler; son test penceresi `end`'de kesilir."""
    if cfg.step_months != cfg.test_months:
        raise ValueError(
            "step_months test_months'a eşit olmalı: küçükse test pencereleri çakışır, "
            "büyükse OOS eğrisinde delik kalır"
        )
    if min(cfg.train_months, cfg.test_months) <= 0:
        raise ValueError("pencere boyları pozitif olmalı")
    out: list[Window] = []
    k = 0
    while True:
        # Her sınır başlangıçtan bir kerede hesaplanır: ay sonu kayması birikmez (31 -> 28 -> 28)
        offset = cfg.train_months + k * cfg.step_months
        test_start = start + pd.DateOffset(months=offset)
        if test_start >= end:
            return out
        test_end = min(start + pd.DateOffset(months=offset + cfg.test_months), end)
        train_start = start + pd.DateOffset(months=offset - cfg.train_months)
        out.append(Window(train_start, test_start - cfg.embargo, test_start, test_end))
        k += 1


def param_stability(selected: list[dict], grid: list[dict]) -> dict:
    """Parametre kararlılığı: pencereden pencereye değişim oranı ve normalize sıçrama.

    switch_rate: ardışık pencerelerde parametrenin değiştiği oran (0 = hiç değişmedi).
    mean_norm_jump: sayısal parametrelerde |p_k - p_(k-1)| / (ızgara aralığı) ortalaması
                    (1 = her pencerede ızgaranın bir ucundan diğerine atlama).
    """
    keys = [k for k in grid[0] if all(isinstance(g[k], int | float) for g in grid)]
    switches, jumps = [], []
    for prev, cur in zip(selected, selected[1:], strict=False):
        switches.append(prev != cur)
        for k in keys:
            span = max(g[k] for g in grid) - min(g[k] for g in grid)
            jumps.append(abs(cur[k] - prev[k]) / span if span else 0.0)
    return {
        "switch_rate": float(np.mean(switches)) if switches else 0.0,
        "mean_norm_jump": float(np.mean(jumps)) if jumps else 0.0,
        "n_unique": len({tuple(sorted(p.items())) for p in selected}),
        "n_windows": len(selected),
    }


def _slice(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df.index >= start) & (df.index < end)]


def _positions(
    bars: pd.DataFrame, fn: StrategyFn, params: dict, start: pd.Timestamp, end: pd.Timestamp
) -> pd.Series:
    hist = bars[bars.index < end]  # pencere sonrası veri strateji fonksiyonuna HİÇ verilmez
    pos = fn(hist, params)
    if not pos.index.equals(hist.index):
        raise ValueError("strateji fonksiyonu girdiyle aynı indeksli seri döndürmeli")
    return pos[pos.index >= start]


def _check_causal(bars: pd.DataFrame, fn: StrategyFn, params: dict, w: Window) -> None:
    """Nedensellik sondası: test başlangıcından önceki pozisyonlar, test penceresi verisi
    eklendiğinde DEĞİŞMEMELİ. Değişiyorsa strateji geleceği görüyordur (ör. tüm seri ortalaması)."""
    full = fn(bars[bars.index < w.test_end], params)
    prefix = fn(bars[bars.index < w.test_start], params)
    a = full[full.index < w.test_start].to_numpy(dtype=float)
    b = prefix.to_numpy(dtype=float)
    if len(a) != len(b) or not np.array_equal(a, b, equal_nan=True):
        raise ValueError(
            f"strateji nedensel değil: {w.test_start} öncesi pozisyonlar sonraki veriye göre "
            f"değişiyor (params={params})"
        )


def _run(
    bars,
    mark,
    funding,
    pos,
    start,
    end,
    *,
    kind,
    params,
    symbol,
    strategy,
    trials_path,
    leverage,
    with_benchmarks=True,
) -> BacktestReport:
    return run_backtest(
        _slice(bars, start, end),
        _slice(mark, start, end),
        pos,
        BacktestConfig(
            symbol=symbol,
            strategy=strategy,
            params=params,
            leverage=leverage,
            kind=kind,
            trials_path=trials_path,
            with_benchmarks=with_benchmarks,
        ),
        funding=_slice(funding, start - FUNDING_PAD, end + FUNDING_PAD),
    )


def _select(bars, mark, funding, fn, grid, w: Window, ctx: dict) -> tuple[dict, float]:
    best_params, best_sr = grid[0], -np.inf
    any_alive = False
    for params in grid:
        pos = _positions(bars, fn, params, w.train_start, w.train_end)
        rep = _run(
            bars,
            mark,
            funding,
            pos,
            w.train_start,
            w.train_end,
            kind="wf_train",
            params=params,
            with_benchmarks=False,
            **ctx,
        )
        sharpe = rep.metrics["sharpe"]
        if not np.isfinite(sharpe):
            raise ValueError(f"eğitim Sharpe'ı sonlu değil ({sharpe}): {params}, {w.train_start}")
        if rep.metrics["bankrupt"]:  # iflas eden parametre Sharpe'ı ne olursa olsun seçilmez
            sharpe = -np.inf
        any_alive = any_alive or np.isfinite(sharpe)
        if sharpe > best_sr:
            best_params, best_sr = params, sharpe
    if not any_alive:
        raise ValueError(f"eğitimde tüm parametreler iflas etti: {w.train_start}")
    return best_params, float(best_sr)


def walk_forward(
    bars: pd.DataFrame,
    mark: pd.DataFrame,
    funding: pd.DataFrame,
    strategy_fn: StrategyFn,
    grid: list[dict],
    cfg: WFConfig,
    *,
    symbol: str,
    strategy: str,
    trials_path: Path,
    leverage: float = 1.0,
) -> WFResult:
    if not grid:
        raise ValueError("parametre ızgarası boş")
    end = bars.index[-1] + pd.Timedelta(hours=1)
    windows = make_windows(bars.index[0], end, cfg)
    if not windows:
        raise ValueError("veri en az bir eğitim + test penceresi için yetersiz")
    ctx = {"symbol": symbol, "strategy": strategy, "trials_path": trials_path, "leverage": leverage}
    rows, segments = [], []
    for w in windows:
        params, train_sr = _select(bars, mark, funding, strategy_fn, grid, w, ctx)
        _check_causal(bars, strategy_fn, params, w)
        segments.append(_positions(bars, strategy_fn, params, w.test_start, w.test_end))
        rows.append({**asdict(w), "params": params, "train_sharpe": train_sr})
    oos_pos = pd.concat(segments)
    oos_start, oos_end = windows[0].test_start, windows[-1].test_end
    oos = _run(
        bars,
        mark,
        funding,
        oos_pos,
        oos_start,
        oos_end,
        kind="wf_oos",
        params={"grid": grid, "cfg": {**asdict(cfg), "embargo": str(cfg.embargo)}},
        **ctx,
    )
    equity = oos.sim.equity
    returns = period_returns(equity, 1.0)  # run_backtest başlangıç özsermayesi = 1
    table = pd.DataFrame(rows)
    table["test_sharpe"] = [_window_sharpe(returns, r["test_start"], r["test_end"]) for r in rows]
    return WFResult(
        windows=table,
        oos=oos,
        oos_equity=equity,
        oos_returns=returns,
        oos_positions=oos_pos,
        stability=param_stability([r["params"] for r in rows], grid),
    )


def _window_sharpe(returns: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Test penceresi Sharpe'ı (günlük getiri, D-8); varyans sıfırsa NaN (gerçek 0'dan
    ayırt edilsin)."""
    r = aggregate_daily(returns[(returns.index >= start) & (returns.index < end)])
    std = r.std(ddof=1)
    return float(r.mean() / std * np.sqrt(DAYS_PER_YEAR)) if std > 0 else float("nan")
