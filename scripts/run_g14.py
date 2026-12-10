"""G-14 geniş evren trend portföyü — K-36 ön kaydına birebir uygun koşu. Holdout KİLİTLİ.

Önkoşul: scripts/g14_data.py daily universe hourly (evren + 1h veri).
Adımlar (hepsi experiments/trials.csv'ye):
  1. 4 deneme (U-LF, U-LS, U-LF-F, U-LS-F) OOS 2022-01-01 – 2025-11-30: `g14_trial`
     (DSR'de G-04'ün 38 `g04_trial`'ı ile birlikte N = 42).
  2. Aynı 4 deneme tam dönem 2020-01-01 – 2025-11-30: `g14_full`; kıyas (a): `g14_benchmark`.
  3. G-04'ün 38 denemesi aynı kodla yeniden üretilir (PBO'nun 42 sütunlu ızgarası için; defterde
     aynı anahtarlar tekilleştirilir).
Rapor: docs/arastirma/g14-sonuclar-2026-12-05.md (ve stdout).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_g04  # noqa: E402  (G-04 denemelerini aynı kodla yeniden üretmek için)

from kripto_lab import analysis, config, report, universe  # noqa: E402
from kripto_lab.backtest import metrics as mx  # noqa: E402
from kripto_lab.backtest import portfolio_engine as pe  # noqa: E402
from kripto_lab.backtest import trials  # noqa: E402
from kripto_lab.backtest.engine import buy_and_hold_equity  # noqa: E402
from kripto_lab.data import loader  # noqa: E402
from kripto_lab.strategies import trend  # noqa: E402
from kripto_lab.strategies import xsec_trend as xs  # noqa: E402
from kripto_lab.validation import dsr, pbo  # noqa: E402

START = config.HISTORY_START
OOS_START = run_g04.OOS_START
END = config.HOLDOUT_START  # hariç
N_EXPECTED_TRIALS = 42
PBO_SPLITS = 16
YEARS_OOS = (2022, 2023, 2024, 2025)
YEARS_FULL = (2020, 2021, 2022, 2023, 2024, 2025)
UNIVERSE_PATH = config.DATA_DIR / "universe" / "g14_universe.csv"
REPORT_PATH = config.PROJECT_ROOT / "docs" / "arastirma" / "g14-sonuclar-2026-12-05.md"


@dataclass
class Run:
    name: str
    equity: pd.Series
    stats: dict = field(default_factory=dict)
    contributions: pd.Series | None = None

    @property
    def daily(self) -> pd.Series:
        return mx.daily_returns(self.equity, 1.0)

    @property
    def hourly(self) -> pd.Series:
        return mx.period_returns(self.equity, 1.0)


@dataclass
class Data:
    universe: dict[pd.Timestamp, list[str]]
    bars: dict[str, pd.DataFrame]
    marks: dict[str, pd.DataFrame]
    funding: dict[str, pd.DataFrame]


def load_data() -> Data:
    u = pd.read_csv(UNIVERSE_PATH, parse_dates=["date"])
    u["date"] = u["date"].dt.tz_localize("UTC")
    uni = {d: list(g.sort_values("rank")["symbol"]) for d, g in u.groupby("date")}
    syms = sorted(u["symbol"].unique())
    bars = {s: loader.load_klines(s) for s in syms}
    marks = {s: loader.load_klines(s, kind="mark") for s in syms}
    funding = {s: loader.load_funding(s) for s in syms}
    return Data(uni, bars, marks, funding)


def _stats(res: pe.PortfolioResult) -> dict:
    gross = res.gross[res.equity > 0]
    return {
        **mx.compute(res.equity),
        "n_trades": res.n_trades,
        "costs_paid": res.fees + res.slippage,
        "liquidation_fees": res.liquidation_fees,
        "funding_paid": res.funding_paid,
        "funding_received": res.funding_received,
        "n_liquidations": res.n_liquidations,
        "avg_gross": float(gross.mean()),
        "max_gross": float(gross.max()),
        "avg_symbols": float(res.n_held.mean()),
        "bankrupt": res.bankrupt,
    }


def simulate(panel: pe.Panel, daily: pd.DataFrame, name: str, kind: str | None) -> Run:
    res = pe.simulate_portfolio(panel, pe.hourly_targets(daily, panel), pe.k36_costs())
    run = Run(name, res.equity, _stats(res), res.contributions)
    if kind is not None:
        _log(run, kind)
    return run


def _log(run: Run, kind: str) -> None:
    eq = run.equity
    trials.append_trial(
        {
            "kind": kind,
            "strategy": f"g14_{run.name}",
            "symbol": "UNIVERSE_TOP20",
            "params": {"trial": run.name, "prereg": "K-36"},
            "data_start": eq.index[0].isoformat(),
            "data_end": eq.index[-1].isoformat(),
            "n_bars": len(eq),
            "leverage": pe.LEVERAGE,
            "sharpe": run.stats["sharpe"],
            "max_drawdown": run.stats["max_drawdown"],
            "n_trades": run.stats["n_trades"],
            "total_return": run.stats["total_return"],
            "cagr": run.stats["cagr"],
            "calmar": run.stats["calmar"],
            "bankrupt": run.stats["bankrupt"],
        },
        config.TRIALS_PATH,
    )


@dataclass
class G14:
    data: Data
    panel_full: pe.Panel
    oos: dict[str, Run] = field(default_factory=dict)
    full: dict[str, Run] = field(default_factory=dict)


def run_g14(data: Data) -> G14:
    full_p = pe.build_panel(data.bars, data.marks, data.funding, START, END)
    oos_p = pe.build_panel(data.bars, data.marks, data.funding, OOS_START, END)
    closes = pe.daily_closes(full_p)
    members = universe.members_matrix(data.universe, closes.index, full_p.symbols)
    f_ann = xs.funding_for_members(data.funding, members, closes)
    g = G14(data, full_p)
    for trial in [*xs.TRIALS.values(), xs.BENCHMARK]:
        print(f"G-14 {trial.name}...", flush=True)
        daily = xs.daily_targets(closes, members, trial, f_ann if trial.funding_filter else None)
        oos_kind = "g14_benchmark" if trial.constant_signal else "g14_trial"
        g.oos[trial.name] = simulate(oos_p, daily, trial.name, oos_kind)
        full_kind = None if trial.constant_signal else "g14_full"
        g.full[trial.name] = simulate(full_p, daily, trial.name, full_kind)
    return g


# --- G-04 denemeleri (PBO ızgarası ve kıyas c) ---------------------------------------------------


def g04_trials() -> tuple[dict[str, pd.Series], run_g04.Result]:
    """38 G-04 denemesinin OOS günlük getirisi + BTC D-LF (kıyas c)."""
    cols: dict[str, pd.Series] = {}
    sleeves: dict[str, dict[str, run_g04.Result]] = {}
    for sym in config.SYMBOLS:
        res = run_g04.run_specs(run_g04._load(sym), OOS_START, "g04_trial")
        sleeves[sym] = res
        cols.update({f"G04:{sym}:{n}": r.daily for n, r in res.items()})
    btc, eth = config.SYMBOLS
    for n in run_g04.PORTFOLIO_OF:
        p = run_g04.portfolio(f"E_{n}", [sleeves[btc][n], sleeves[eth][n]], "g04_trial")
        cols[f"G04:PORT:E_{n}"] = p.daily
    return cols, sleeves[btc]["D_LF"]


# --- rapor ---------------------------------------------------------------------------------------

COLS = [
    ("Sharpe", "sharpe", "{:.2f}"),
    ("Sortino", "sortino", "{:.2f}"),
    ("CAGR", "cagr", "{:+.1%}"),
    ("Maks. DD", "max_drawdown", "{:.1%}"),
    ("Calmar", "calmar", "{:.2f}"),
    ("İşlem", "n_trades", "{:.0f}"),
    ("Ücret+slip", "costs_paid", "{:.3f}"),
    ("Fund. ödenen", "funding_paid", "{:.3f}"),
    ("Fund. tahsil", "funding_received", "{:.3f}"),
    ("Likid.", "n_liquidations", "{:.0f}"),
    ("Likid. ücreti", "liquidation_fees", "{:.3f}"),
    ("Ort. brüt kald.", "avg_gross", "{:.2f}"),
    ("Maks. brüt kald.", "max_gross", "{:.2f}"),
    ("Ort. sembol", "avg_symbols", "{:.1f}"),
    ("İflas", "bankrupt", "{}"),
]


def table(rows: list[Run], extra: dict[str, str] | None = None) -> list[str]:
    with_x = extra is not None
    head = "| Aday | " + " | ".join(c[0] for c in COLS) + (" | DSR |" if with_x else " |")
    lines = [head, "|" + "---|" * (len(COLS) + 1 + int(with_x))]
    for r in rows:
        cells = " | ".join(report.fmt_cell(r.stats.get(k), f) for _, k, f in COLS)
        tail = f" | {extra.get(r.name, '')} |" if with_x else " |"
        lines.append(f"| {r.name} | {cells}{tail}")
    return lines


def yearly(rows: list[Run], years: tuple[int, ...]) -> list[str]:
    out = ["| Aday | " + " | ".join(map(str, years)) + " |", "|" + "---|" * (len(years) + 1)]
    for r in rows:
        y = analysis.yearly_returns(r.daily)
        cells = " | ".join(report.fmt_cell(y.get(k), "{:+.1%}") for k in years)
        out.append(f"| {r.name} | {cells} |")
    return out


def regimes(rows: list[Run], reg: pd.Series) -> list[str]:
    out = [
        "| Aday | Boğa (gün / yıllık ort.) | Ayı | Yatay | Yalnız tek rejimde kazanıyor |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        t = analysis.regime_table(r.daily, reg)
        cells = [
            f"{int(t.loc[k, 'gün'])} / {t.loc[k, 'yıllık_ort_getiri']:+.0%}"
            for k in analysis.REGIMES
        ]
        flag = analysis.single_regime_winner(t) or ""
        out.append(f"| {r.name} | " + " | ".join(cells) + f" | {flag} |")
    return out


def contributions(r: Run) -> list[str]:
    c = r.contributions.sort_values()
    c = c[c != 0]
    top = ", ".join(f"{s} {v:+.3f}" for s, v in c.iloc[::-1].head(5).items())
    bottom = ", ".join(f"{s} {v:+.3f}" for s, v in c.head(5).items())
    return [f"- **{r.name}** kazandıran: {top}", f"  kaybettiren: {bottom}"]


def universe_stats(g: G14) -> list[str]:
    u = g.data.universe
    syms = sorted({s for v in u.values() for s in v})
    last_bar = {s: pe._traded_bars(g.data.bars[s]).index.max() for s in syms}  # K-37 (l)
    delisted = sorted(s for s, t in last_bar.items() if t < END - pd.Timedelta(days=2))
    sizes = pd.Series({d: len(v) for d, v in u.items()})
    p = g.panel_full
    filled = {s: k for s, k in p.n_filled.items() if k}
    breaks = {
        s: int(p.seg_end[:, j].sum()) for j, s in enumerate(p.symbols) if p.seg_end[:, j].any()
    }
    return [
        f"- Seçim sayısı: {len(u)} ({min(u):%Y-%m} – {max(u):%Y-%m}; öncesinde 180 günlük geçmişi "
        f"olan sembol yok, K-37 k); ay başına sembol: min {sizes.min()}, "
        f"ort. {sizes.mean():.1f}, maks {sizes.max()}",
        f"- Evrene en az bir kez giren sembol: **{len(syms)}**",
        f"- Holdout başından önce işlemi biten (son hacimli bar; delist / ticker değişimi) sembol: "
        f"{len(delisted)} — " + ", ".join(f"{s} ({last_bar[s]:%Y-%m-%d})" for s in delisted),
        f"- Doldurulan eksik 1h bar (≤72 saat): {sum(filled.values())} saat, {len(filled)} sembol",
        f"- Doldurulan mark barı (≤72 saat): {sum(p.n_mark_filled.values())} saat, "
        f"{sum(1 for k in p.n_mark_filled.values() if k)} sembol",
        f"- Segment sonu (delist / >72 saat kopma) olayı: {breaks}",
    ]


@dataclass
class Evaluation:
    n: int
    var_sr: float
    dsr_cells: dict[str, str]
    passed: list[str]
    pbo_all: pbo.PBOResult
    pbo_g14: pbo.PBOResult


def evaluate(cand: list[Run], g04_cols: dict[str, pd.Series]) -> Evaluation:
    n, var_sr = dsr.trial_stats(
        config.TRIALS_PATH, config.DAYS_PER_YEAR, kinds={"g04_trial", "g14_trial"}
    )
    if n != N_EXPECTED_TRIALS:
        raise RuntimeError(f"deneme sayısı {n} != ön kayıttaki {N_EXPECTED_TRIALS}")
    d_res = {r.name: dsr.deflated_sharpe_daily(r.hourly, n, var_sr) for r in cand}
    matrix = pd.DataFrame({**g04_cols, **{f"G14:{r.name}": r.daily for r in cand}})
    if matrix.shape[1] != N_EXPECTED_TRIALS or matrix.isna().any().any():
        raise RuntimeError(
            f"PBO matrisi hatalı: {matrix.shape}, NaN={int(matrix.isna().sum().sum())}"
        )
    return Evaluation(
        n=n,
        var_sr=var_sr,
        dsr_cells={k: f"{d.dsr:.3f} {'GEÇER' if d.passes else 'geçmez'}" for k, d in d_res.items()},
        passed=[k for k, d in d_res.items() if d.passes],
        pbo_all=pbo.pbo_cscv(matrix, PBO_SPLITS),
        pbo_g14=pbo.pbo_cscv(matrix[[c for c in matrix if c.startswith("G14:")]], PBO_SPLITS),
    )


def render(g: G14, cand: list[Run], bench: list[Run], ev: Evaluation, reg: pd.Series) -> str:
    full = [g.full[k] for k in [*xs.TRIALS, "U-BENCH"]]
    out = [
        "# G-14 sonuçları (K-36 ön kaydı)",
        "",
        f"Üretildi: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. Holdout kilitli. OOS = 2022-01-01 – "
        "2025-11-30. Tüm maliyetler (taker %0.05; slippage BTC/ETH 2 bp, diğer 5 bp), gerçek "
        "funding, mark price likidasyonu (sembol başına izole marj, kaldıraç ayarı 3). Değerler "
        "başlangıç sermayesinin katı; Sharpe/Sortino günlük getiriden. U-BENCH = kıyas (a).",
        "",
        "## Evren",
        "",
        *universe_stats(g),
        "",
        "## OOS sonuçları (2022-01 – 2025-11)",
        "",
        f"DSR: N = {ev.n}, V[SR] (günlük) = {ev.var_sr:.3e} "
        f"(yıllık Sharpe std {np.sqrt(ev.var_sr * config.DAYS_PER_YEAR):.2f}).",
        "",
        *table(cand, ev.dsr_cells),
        "",
        "**Kıyaslar**",
        "",
        *table(bench),
        "",
        "## PBO (CSCV, S=16, günlük getiri, OOS)",
        "",
        f"- Birleşik ızgara (G-04 38 + G-14 4 = 42): PBO = {ev.pbo_all.pbo:.3f}; IS en iyisinin "
        f"OOS zarar olasılığı {ev.pbo_all.prob_oos_loss:.3f}",
        f"- Yalnız G-14 (4 deneme): PBO = {ev.pbo_g14.pbo:.3f}",
        "",
        "## DSR eşiği (%95)",
        "",
        f"Geçen aday: {', '.join(ev.passed) or 'YOK'}",
        "",
        "## Tam dönem 2020-01-01 – 2025-11-30",
        "",
        *table(full),
        "",
        "## Yıllık getiri (OOS; 2025 = Ocak–Kasım)",
        "",
        *yearly([*cand, *bench], YEARS_OOS),
        "",
        "## Yıllık getiri (tam dönem)",
        "",
        *yearly(full, YEARS_FULL),
        "",
        "## Rejim analizi (OOS; BTC 200g SMA'nın 20g değişimi ±%1, önceki gün kapanışı — D-17)",
        "",
        *regimes([*cand, bench[0]], reg),
        "",
        "## Sembol katkısı (OOS; başlangıç sermayesi birimi, ilk 5 / son 5)",
        "",
        *[line for r in [*cand, bench[0]] for line in contributions(r)],
    ]
    return "\n".join(out) + "\n"


def main() -> None:
    g = run_g14(load_data())
    print("G-04 denemeleri (PBO ızgarası)...", flush=True)
    g04_cols, btc_dlf = g04_trials()
    cand = [g.oos[k] for k in xs.TRIALS]
    ev = evaluate(cand, g04_cols)
    btc = loader.load_klines("BTCUSDT")
    bh = buy_and_hold_equity(btc[btc.index >= OOS_START])
    bench = [
        g.oos["U-BENCH"],
        Run("BTC B&H (maliyetsiz)", bh, dict(mx.compute(bh))),
        Run("G-04 BTC D-LF", btc_dlf.equity, dict(btc_dlf.stats)),
    ]
    reg = analysis.regimes(trend.daily_bars(btc)["close"])
    text = render(g, cand, bench, ev, reg)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
