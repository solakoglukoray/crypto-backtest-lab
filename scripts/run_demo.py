"""G-02 demo: günlük SMA200 (motoru göstermek için; optimizasyon YOK). Holdout KİLİTLİ.
Denemeler experiments/demo_trials.csv'ye yazılır (gerçek deneme defterine karışmaz).

Kullanım (PowerShell):  .\\.venv\\Scripts\\python.exe scripts\\run_demo.py
"""

from __future__ import annotations

from kripto_lab import config, report
from kripto_lab.backtest import trials
from kripto_lab.backtest.engine import BacktestConfig, run_backtest
from kripto_lab.data import loader
from kripto_lab.strategies import demo_sma

ROWS = [
    ("Toplam getiri", "total_return", "{:+.1%}"),
    ("CAGR", "cagr", "{:+.1%}"),
    ("Yıllık volatilite", "volatility", "{:.1%}"),
    ("Sharpe", "sharpe", "{:.2f}"),
    ("Sortino", "sortino", "{:.2f}"),
    ("Maks. drawdown", "max_drawdown", "{:.1%}"),
    ("Calmar", "calmar", "{:.2f}"),
    ("İşlem sayısı", "n_trades", "{:.0f}"),
    ("Ort. elde tutma (gün)", "avg_holding_days", "{:.1f}"),
    ("Piyasada kalma", "time_in_market", "{:.0%}"),
    ("Ücret+slippage (başl. sermaye x)", "costs_paid", "{:.2f}"),
    ("Funding net ödenen (başl. sermaye x)", "funding_paid", "{:+.2f}"),
    ("Likidasyon", "n_liquidations", "{:.0f}"),
    ("İflas (D-14)", "bankrupt", "{}"),
]


def _fmt(fmt: str, value: object) -> str:
    return report.fmt_cell(value, fmt)


def _enrich(m: dict) -> dict:
    out = dict(m)
    if "avg_holding_hours" in out:
        out["avg_holding_days"] = out["avg_holding_hours"] / 24
        out["costs_paid"] = out["fees_paid"] + out["slippage_paid"]
    return out


def main() -> None:
    for symbol in config.SYMBOLS:
        bars = loader.load_klines(symbol)
        mark = loader.load_klines(symbol, kind="mark").reindex(bars.index)
        funding = loader.load_funding(symbol)
        rep = run_backtest(
            bars,
            mark,
            demo_sma.positions(bars),
            BacktestConfig(
                symbol=symbol,
                strategy=demo_sma.NAME,
                params={"window_days": demo_sma.DEFAULT_WINDOW_DAYS},
                leverage=1.0,
                trials_path=config.DEMO_TRIALS_PATH,
            ),
            funding=funding,
        )
        cols = [
            _enrich(rep.metrics),
            _enrich(rep.benchmarks["perp_buy_and_hold"]),
            _enrich(rep.benchmarks["buy_and_hold"]),
        ]
        print(f"\n### {symbol}  {bars.index[0]:%Y-%m-%d} – {bars.index[-1]:%Y-%m-%d %H:%M} UTC\n")
        print(
            "| Metrik | SMA200 demo (1x, maliyetli) | Perp B&H (1x, maliyet+funding) "
            "| B&H (maliyetsiz) |"
        )
        print("|---|---|---|---|")
        for label, key, fmt in ROWS:
            print(f"| {label} | " + " | ".join(_fmt(fmt, c.get(key)) for c in cols) + " |")
    print(f"\nDemo deneme sayısı: {trials.count_trials(config.DEMO_TRIALS_PATH)}")


if __name__ == "__main__":
    main()
