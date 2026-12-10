"""G-04 trend stratejisi adayları — K-28 ön kaydına birebir uygun koşu. Holdout KİLİTLİ.

Adımlar (hepsi experiments/trials.csv'ye yazılır):
  1. 18 aday × 2 sembol, sabit parametreyle OOS döneminde (2022-01-01 – 2025-11-30): `g04_trial`
     + 2 portföy (E) = 38 deneme -> DSR'nin N'i ve V[SR]'si, PBO matrisi.
  2. A ve B aileleri (LS, LF ayrı): G-03 walk-forward (24/6/6, embargo 7g) -> `wf_train`/`wf_oos`.
  3. C, D, E tam dönem (2020-01-01 – 2025-11-30): `g04_full`.
  4. Kıyaslar: maliyetsiz B&H, perp B&H, vol-targeted B&H (`g04_benchmark`).
Rapor: docs/arastirma/g04-sonuclar-2026-12-02.md (ve stdout).

Kullanım (PowerShell):  .\\.venv\\Scripts\\python.exe scripts\\run_g04.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from kripto_lab import analysis, config, report
from kripto_lab.backtest import metrics as mx
from kripto_lab.backtest import trials
from kripto_lab.backtest.engine import (
    BacktestConfig,
    BacktestReport,
    buy_and_hold_equity,
    run_backtest,
)
from kripto_lab.data import loader
from kripto_lab.strategies import trend
from kripto_lab.validation import dsr, pbo
from kripto_lab.validation.walkforward import WFConfig, WFResult, walk_forward

OOS_START = pd.Timestamp("2022-01-01", tz="UTC")
N_EXPECTED_TRIALS = 38
PBO_SPLITS = 16
WF_FAMILIES = [("A", False), ("A", True), ("B", False), ("B", True)]
DIRECT = ("C_LS", "C_LF", "D_LS", "D_LF")
PORTFOLIO_OF = ("C_LS", "D_LS")
YEARS = (2022, 2023, 2024, 2025)
REPORT_PATH = config.PROJECT_ROOT / "docs" / "arastirma" / "g04-sonuclar-2026-12-02.md"
FUNDING_PAD = pd.Timedelta(hours=8)


@dataclass
class Result:
    """Bir aday/kıyas: saatlik özsermaye (başlangıç 1) + özet."""

    name: str
    symbol: str
    equity: pd.Series
    stats: dict = field(default_factory=dict)
    exposure: pd.Series | None = None  # bar başına |maruziyet| (D-23 portföy kaldıracı için)

    @property
    def daily(self) -> pd.Series:
        return mx.daily_returns(self.equity, 1.0)

    @property
    def hourly(self) -> pd.Series:
        return mx.period_returns(self.equity, 1.0)


@dataclass
class Market:
    symbol: str
    bars: pd.DataFrame
    mark: pd.DataFrame
    funding: pd.DataFrame


def _load(symbol: str) -> Market:
    bars = loader.load_klines(symbol)
    mark = loader.load_klines(symbol, kind="mark").reindex(bars.index)
    return Market(symbol, bars, mark, loader.load_funding(symbol))


def _from(df: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    return df[df.index >= start]


def _run(
    m: Market, pos: pd.Series, start: pd.Timestamp, name: str, kind: str, params: dict
) -> BacktestReport:
    return run_backtest(
        _from(m.bars, start),
        _from(m.mark, start),
        pos[pos.index >= start],
        BacktestConfig(
            symbol=m.symbol,
            strategy=f"g04_{name}",
            params=params,
            leverage=trend.LEVERAGE,
            kind=kind,
            trials_path=config.TRIALS_PATH,
        ),
        funding=_from(m.funding, start - FUNDING_PAD),
    )


def _stats(rep: BacktestReport) -> dict:
    return {**rep.metrics, **analysis.ledger_summary(rep.sim.ledger)}


def _spec_params(spec: trend.Spec) -> dict:
    return {"family": spec.family, "variant": spec.variant, "param": spec.param}


def run_specs(m: Market, start: pd.Timestamp, kind: str, only: tuple[str, ...] = ()) -> dict:
    out = {}
    for spec in trend.preregistered_specs():
        if only and spec.name not in only:
            continue
        pos = trend.positions(m.bars, spec, m.funding)
        rep = _run(m, pos, start, spec.name, kind, _spec_params(spec))
        out[spec.name] = Result(
            spec.name, m.symbol, rep.sim.equity, _stats(rep), rep.sim.ledger["exposure"]
        )
    return out


def walk_forward_family(m: Market, family: str, long_only: bool) -> tuple[Result, WFResult]:
    def fn(hist: pd.DataFrame, params: dict) -> pd.Series:
        return trend.positions(hist, trend.Spec(family, long_only, params["param"]), m.funding)

    name = f"WF_{family}_{'LF' if long_only else 'LS'}"
    res = walk_forward(
        m.bars,
        m.mark,
        m.funding,
        fn,
        [{"param": p} for p in trend.GRIDS[family]],
        WFConfig(),
        symbol=m.symbol,
        strategy=f"g04_{name}",
        trials_path=config.TRIALS_PATH,
        leverage=trend.LEVERAGE,
    )
    res_ = Result(name, m.symbol, res.oos_equity, _stats(res.oos), res.oos.sim.ledger["exposure"])
    return res_, res


def benchmarks(m: Market, start: pd.Timestamp) -> dict[str, Result]:
    pos = trend.positions(m.bars, trend.Spec("BH"), m.funding)
    rep = _run(m, pos, start, "VT_BH", "g04_benchmark", {"family": "BH", "start": str(start)})
    bh = buy_and_hold_equity(_from(m.bars, start))
    return {
        "BH": Result("BH", m.symbol, bh, dict(mx.compute(bh))),
        "PERP_BH": Result(
            "PERP_BH", m.symbol, pd.Series(dtype=float), dict(rep.benchmarks["perp_buy_and_hold"])
        ),
        "VT_BH": Result("VT_BH", m.symbol, rep.sim.equity, _stats(rep), rep.sim.ledger["exposure"]),
    }


SCALED = ("costs_paid", "funding_paid", "funding_received")
SUMMED = ("n_trades", "n_liquidations")


def portfolio(name: str, sleeves: list[Result], kind: str | None) -> Result:
    """%50/%50 başlangıçlı ayrı alt hesaplar (motor özsermayede 1. dereceden homojen:
    0.5 sermayeli alt hesap = 0.5 × 1 sermayeli koşu)."""
    eq = trend.portfolio_equity([0.5 * s.equity for s in sleeves])
    met: dict = dict(mx.compute(eq))
    for k in SCALED:
        if all(k in s.stats for s in sleeves):
            met[k] = sum(0.5 * s.stats[k] for s in sleeves)
    for k in SUMMED:
        if all(k in s.stats for s in sleeves):
            met[k] = sum(s.stats[k] for s in sleeves)
    met["bankrupt"] = any(bool(s.stats.get("bankrupt", False)) for s in sleeves)
    if all(s.exposure is not None for s in sleeves):  # D-23: özsermaye ağırlıklı brüt kaldıraç
        gross = analysis.portfolio_gross_exposure(
            [0.5 * s.equity for s in sleeves], [s.exposure for s in sleeves]
        )
        in_market = gross[gross > 0]
        met["avg_leverage_in_market"] = float(in_market.mean()) if len(in_market) else 0.0
    if kind is not None:
        _log_portfolio(name, kind, eq, met, sleeves)
    return Result(name, "BTC+ETH", eq, met)


def _log_portfolio(name: str, kind: str, eq: pd.Series, met: dict, sleeves: list[Result]) -> None:
    trials.append_trial(
        {
            "kind": kind,
            "strategy": f"g04_{name}",
            "symbol": "BTCUSDT+ETHUSDT",
            "params": {"sleeves": [s.name for s in sleeves], "weights": [0.5, 0.5]},
            "data_start": eq.index[0].isoformat(),
            "data_end": eq.index[-1].isoformat(),
            "n_bars": len(eq),
            "leverage": trend.LEVERAGE,
            "sharpe": met["sharpe"],
            "max_drawdown": met["max_drawdown"],
            "n_trades": met.get("n_trades", 0),
            "total_return": met["total_return"],
            "cagr": met["cagr"],
            "calmar": met["calmar"],
            "bankrupt": met["bankrupt"],
        },
        config.TRIALS_PATH,
    )


# --- rapor tabloları -----------------------------------------------------------------------------

COLS = [
    ("Sharpe", "sharpe", "{:.2f}"),
    ("Sortino", "sortino", "{:.2f}"),
    ("CAGR", "cagr", "{:+.1%}"),
    ("Maks. DD", "max_drawdown", "{:.1%}"),
    ("Calmar", "calmar", "{:.2f}"),
    ("İşlem", "n_trades", "{:.0f}"),
    ("Ücret+slip", "costs_paid", "{:.3f}"),
    ("Funding ödenen", "funding_paid", "{:.3f}"),
    ("Funding tahsil", "funding_received", "{:.3f}"),
    ("Likid.", "n_liquidations", "{:.0f}"),
    ("Ort. kaldıraç*", "avg_leverage_in_market", "{:.2f}"),
    ("İflas", "bankrupt", "{}"),
]


def _cell(stats: dict, key: str, fmt: str) -> str:
    return report.fmt_cell(stats.get(key), fmt)  # D-19: NaN / ∞ / eksik ayrı


def metrics_table(rows: list[Result], dsr_cells: dict[str, str] | None = None) -> list[str]:
    with_dsr = dsr_cells is not None
    head = "| Aday | " + " | ".join(c[0] for c in COLS) + (" | DSR |" if with_dsr else " |")
    lines = [head, "|" + "---|" * (len(COLS) + 1 + int(with_dsr))]
    for r in rows:
        cells = " | ".join(_cell(r.stats, k, f) for _, k, f in COLS)
        tail = f" | {dsr_cells.get(r.name, '')} |" if with_dsr else " |"
        lines.append(f"| {r.name} | {cells}{tail}")
    return lines


def yearly_row(sym: str, r: Result) -> str:
    y = analysis.yearly_returns(r.daily)
    return f"| {sym} | {r.name} | " + " | ".join(f"{y.get(yr, np.nan):+.1%}" for yr in YEARS) + " |"


def regime_row(sym: str, r: Result, reg: pd.Series) -> str:
    t = analysis.regime_table(r.daily, reg)
    cells = [
        f"{int(t.loc[k, 'gün'])} / {t.loc[k, 'yıllık_ort_getiri']:+.0%}" for k in analysis.REGIMES
    ]
    return (
        f"| {sym} | {r.name} | "
        + " | ".join(cells)
        + f" | {analysis.single_regime_winner(t) or ''} |"
    )


# --- akış ----------------------------------------------------------------------------------------


@dataclass
class SymbolRun:
    trials: dict[str, Result]
    wf: list[tuple[Result, WFResult]]
    bench: dict[str, Result]
    full: dict[str, Result]

    @property
    def candidates(self) -> list[Result]:
        return [r for r, _ in self.wf] + [self.trials[n] for n in DIRECT]


def run_symbol(m: Market) -> SymbolRun:
    print(f"{m.symbol}: 18 sabit parametreli deneme (OOS)...", flush=True)
    fixed = run_specs(m, OOS_START, "g04_trial")
    print(f"{m.symbol}: walk-forward A/B (LS, LF)...", flush=True)
    wf = [walk_forward_family(m, f, lo) for f, lo in WF_FAMILIES]
    print(f"{m.symbol}: kıyaslar ve tam dönem...", flush=True)
    full = run_specs(m, m.bars.index[0], "g04_full", only=DIRECT)
    full.update({f"{k} (kıyas)": v for k, v in benchmarks(m, m.bars.index[0]).items()})
    return SymbolRun(fixed, wf, benchmarks(m, OOS_START), full)


@dataclass
class Study:
    markets: dict[str, Market]
    runs: dict[str, SymbolRun]
    port: dict[str, Result]
    port_full: dict[str, Result]
    port_bench: dict[str, Result]
    n_trials: int = 0
    var_sr: float = float("nan")
    dsr_res: dict[tuple[str, str], dsr.DSRResult] = field(default_factory=dict)

    def dsr_cells(self, sym: str) -> dict[str, str]:
        return {
            n: f"{d.dsr:.3f} {'GEÇER' if d.passes else 'geçmez'}"
            for (s, n), d in self.dsr_res.items()
            if s == sym
        }

    def with_bench(self, sym: str, keys: tuple[str, ...] = ("BH", "VT_BH")) -> list[Result]:
        return self.runs[sym].candidates + [self.runs[sym].bench[k] for k in keys]


def build_study() -> Study:
    markets = {s: _load(s) for s in config.SYMBOLS}
    runs = {s: run_symbol(m) for s, m in markets.items()}
    btc, eth = config.SYMBOLS

    def pair(src: str, n: str) -> list[Result]:
        return [getattr(runs[btc], src)[n], getattr(runs[eth], src)[n]]

    return Study(
        markets=markets,
        runs=runs,
        port={f"E_{n}": portfolio(f"E_{n}", pair("trials", n), "g04_trial") for n in PORTFOLIO_OF},
        port_full={f"E_{n}": portfolio(f"E_{n}", pair("full", n), None) for n in PORTFOLIO_OF},
        port_bench={k: portfolio(f"{k} 50/50", pair("bench", k), None) for k in ("BH", "VT_BH")},
    )


def compute_dsr(st: Study) -> None:
    st.n_trials, st.var_sr = dsr.trial_stats(
        config.TRIALS_PATH, config.DAYS_PER_YEAR, kinds={"g04_trial"}
    )
    if st.n_trials != N_EXPECTED_TRIALS:
        raise RuntimeError(f"deneme sayısı {st.n_trials} != ön kayıttaki {N_EXPECTED_TRIALS}")
    pairs = [(sym, r) for sym in config.SYMBOLS for r in st.runs[sym].candidates]
    pairs += [("BTC+ETH", r) for r in st.port.values()]
    for sym, r in pairs:
        st.dsr_res[(sym, r.name)] = dsr.deflated_sharpe_daily(r.hourly, st.n_trials, st.var_sr)


def render_header(st: Study) -> list[str]:
    return [
        "# G-04 sonuçları (K-28 ön kaydı)",
        "",
        f"Üretildi: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. Veri 2020-01-01 – 2025-11-30 "
        "(holdout kilitli). OOS = 2022-01-01 – 2025-11-30. Tüm maliyetler, gerçek funding, mark "
        "price likidasyonu dahil; motor kaldıracı 3 (izole marj = notional/3). Ücret/funding "
        "değerleri başlangıç sermayesinin katı. Sharpe/Sortino günlük getiriden (D-8).",
        "",
        "\\* Ort. kaldıraç = piyasadayken ortalama |maruziyet|. PERP_BH satırında 'Funding "
        "ödenen' NET toplamdır (ödenen − tahsil edilen).",
        "",
        f"DSR kurulumu: N = {st.n_trials}, V[SR] (günlük) = {st.var_sr:.3e} "
        f"(denemelerin yıllık Sharpe std'si {np.sqrt(st.var_sr * config.DAYS_PER_YEAR):.2f}).",
    ]


def render_candidates(st: Study) -> list[str]:
    out: list[str] = []
    for sym in config.SYMBOLS:
        out += ["", f"## {sym} — OOS", ""]
        out += metrics_table(st.with_bench(sym, ("BH", "PERP_BH", "VT_BH")), st.dsr_cells(sym))
    out += ["", "## Portföy E (BTC + ETH, %50/%50 alt hesap) — OOS", ""]
    rows = list(st.port.values()) + list(st.port_bench.values())
    return out + metrics_table(rows, st.dsr_cells("BTC+ETH"))


def render_walk_forward(st: Study) -> list[str]:
    out = ["", "## Walk-forward: pencere başına seçilen parametre (test Sharpe)", ""]
    for sym in config.SYMBOLS:
        for r, res in st.runs[sym].wf:
            cells = ", ".join(
                f"{w.test_start:%Y-%m}: {w.params['param']} ({w.test_sharpe:.2f})"
                for w in res.windows.itertuples()
            )
            s = res.stability
            out.append(
                f"- {sym} {r.name}: {cells} — değişim oranı {s['switch_rate']:.2f}, "
                f"farklı parametre {s['n_unique']}/{s['n_windows']}"
            )
    return out


def render_pbo(st: Study) -> list[str]:
    cols = {f"{s}:{n}": r.daily for s in config.SYMBOLS for n, r in st.runs[s].trials.items()}
    cols.update({f"PORT:{n}": r.daily for n, r in st.port.items()})
    matrix = pd.DataFrame(cols)
    if matrix.shape[1] != N_EXPECTED_TRIALS or matrix.isna().any().any():
        raise RuntimeError(f"PBO matrisi hatalı: {matrix.shape}, NaN={matrix.isna().sum().sum()}")
    p_all = pbo.pbo_cscv(matrix, n_splits=PBO_SPLITS)
    out = ["", "## PBO (CSCV, S=16, günlük getiri, OOS dönemi)", ""]
    out.append(
        f"- Tüm 38 deneme (birincil): PBO = {p_all.pbo:.3f}; IS en iyisinin OOS'ta zarar etme "
        f"olasılığı {p_all.prob_oos_loss:.3f} ({p_all.n_combinations} kombinasyon)"
    )
    for sym in config.SYMBOLS:
        p = pbo.pbo_cscv(matrix[[c for c in matrix if c.startswith(f"{sym}:")]], PBO_SPLITS)
        out.append(
            f"- {sym} (18 deneme): PBO = {p.pbo:.3f}; OOS zarar olasılığı {p.prob_oos_loss:.3f}"
        )
    return out


def render_full_period(st: Study) -> list[str]:
    out = ["", "## Tam dönem 2020-01-01 – 2025-11-30 (C, D, E; parametresiz)", ""]
    for sym in config.SYMBOLS:
        out += [f"**{sym}**", "", *metrics_table(list(st.runs[sym].full.values())), ""]
    return out + ["**Portföy E**", "", *metrics_table(list(st.port_full.values()))]


def render_yearly(st: Study) -> list[str]:
    out = ["", "## Yıllık getiri (OOS; 2025 = Ocak–Kasım)", ""]
    out += ["| Sembol | Aday | " + " | ".join(map(str, YEARS)) + " |", "|" + "---|" * 6]
    for sym in config.SYMBOLS:
        out += [yearly_row(sym, r) for r in st.with_bench(sym)]
    return out + [yearly_row("BTC+ETH", r) for r in [*st.port.values(), *st.port_bench.values()]]


def render_regimes(st: Study) -> list[str]:
    out = ["", "## Rejim analizi (OOS; 200g SMA'nın 20g değişimi ±%1)", ""]
    out += [
        "| Sembol | Aday | Boğa (gün / yıllık ort.) | Ayı | Yatay | Yalnız tek rejimde kazanıyor |",
        "|---|---|---|---|---|---|",
    ]
    regs = {s: analysis.regimes(trend.daily_bars(m.bars)["close"]) for s, m in st.markets.items()}
    for sym in config.SYMBOLS:
        out += [regime_row(sym, r, regs[sym]) for r in st.with_bench(sym)]
    return out + [regime_row("BTC+ETH", r, regs[config.SYMBOLS[0]]) for r in st.port.values()]


def render_correlation_and_verdict(st: Study) -> list[str]:
    btc, eth = config.SYMBOLS
    out = ["", "## BTC–ETH günlük getiri korelasyonu (OOS)", ""]
    for r_b, r_e in zip(st.runs[btc].candidates, st.runs[eth].candidates, strict=True):
        out.append(f"- {r_b.name}: {r_b.daily.corr(r_e.daily):.2f}")
    for k in ("BH", "VT_BH"):
        out.append(f"- {k}: {st.runs[btc].bench[k].daily.corr(st.runs[eth].bench[k].daily):.2f}")
    passed = [f"{s} {n}" for (s, n), d in st.dsr_res.items() if d.passes]
    return out + ["", "## DSR eşiği (%95)", "", f"Geçen aday: {', '.join(passed) or 'YOK'}"]


RENDERERS = (
    render_header,
    render_candidates,
    render_walk_forward,
    render_pbo,
    render_full_period,
    render_yearly,
    render_regimes,
    render_correlation_and_verdict,
)


def main() -> None:
    st = build_study()
    compute_dsr(st)
    text = "\n".join(line for render in RENDERERS for line in render(st)) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
