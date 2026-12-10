"""G-03 demo: walk-forward + DSR + PBO, yalnızca ÇERÇEVEYİ göstermek için.

SMA trend stratejisi, ızgara {50, 100, 150, 200, 250} gün; holdout dışı veri (2020-01-01 –
2025-11-30). Tüm denemeler experiments/demo_trials.csv'ye yazılır.

Kullanım (PowerShell):  .\\.venv\\Scripts\\python.exe scripts\\run_walkforward_demo.py
"""

from __future__ import annotations

import pandas as pd

from kripto_lab import config
from kripto_lab.backtest.engine import BacktestConfig, run_backtest
from kripto_lab.backtest.metrics import daily_returns
from kripto_lab.data import loader
from kripto_lab.strategies import demo_sma
from kripto_lab.validation import dsr, pbo
from kripto_lab.validation.walkforward import WFConfig, walk_forward

GRID = [{"window_days": d} for d in (50, 100, 150, 200, 250)]
PBO_SPLITS = 16


def sma_strategy(hist: pd.DataFrame, params: dict) -> pd.Series:
    return demo_sma.positions(hist, window_days=params["window_days"])


def _load(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bars = loader.load_klines(symbol)
    mark = loader.load_klines(symbol, kind="mark").reindex(bars.index)
    return bars, mark, loader.load_funding(symbol)


def _pbo_matrix(symbol: str, bars, mark, funding) -> pd.DataFrame:
    cols = {}
    for params in GRID:
        rep = run_backtest(
            bars,
            mark,
            sma_strategy(bars, params),
            BacktestConfig(
                symbol=symbol,
                strategy="demo_sma_pbo",
                params=params,
                kind="pbo_matrix",
                trials_path=config.DEMO_TRIALS_PATH,
            ),
            funding=funding,
        )
        cols[params["window_days"]] = daily_returns(rep.sim.equity, 1.0)  # D-8
    return pd.DataFrame(cols)


def main() -> None:
    results = {}
    for symbol in config.SYMBOLS:
        bars, mark, funding = _load(symbol)
        res = walk_forward(
            bars,
            mark,
            funding,
            sma_strategy,
            GRID,
            WFConfig(),
            symbol=symbol,
            strategy="demo_sma_wf",
            trials_path=config.DEMO_TRIALS_PATH,
        )
        matrix = _pbo_matrix(symbol, bars, mark, funding)
        results[symbol] = (res, pbo.pbo_cscv(matrix, n_splits=PBO_SPLITS))

    for symbol, (res, p) in results.items():
        # N: bu sembolde, bu stratejide denenen farklı (parametre, eğitim penceresi) sayısı
        n_trials, var_sr = dsr.trial_stats(
            config.DEMO_TRIALS_PATH,
            config.DAYS_PER_YEAR,  # D-8: günlük
            kinds={"wf_train"},
            strategy="demo_sma_wf",
            symbol=symbol,
        )
        d = dsr.deflated_sharpe_daily(res.oos_returns, n_trials, var_sr)
        m = res.oos.metrics
        perp = res.oos.benchmarks["perp_buy_and_hold"]
        spot = res.oos.benchmarks["buy_and_hold"]
        print(
            f"\n### {symbol} — walk-forward OOS "
            f"{res.oos_equity.index[0]:%Y-%m-%d} – {res.oos_equity.index[-1]:%Y-%m-%d}\n"
        )
        print("| Pencere (test) | Seçilen SMA (gün) | Eğitim Sharpe | Test Sharpe |")
        print("|---|---|---|---|")
        for r in res.windows.itertuples():
            print(
                f"| {r.test_start:%Y-%m-%d} – {r.test_end:%Y-%m-%d} | "
                f"{r.params['window_days']} | {r.train_sharpe:.2f} | {r.test_sharpe:.2f} |"
            )
        print("\n| OOS metrik | WF SMA | Perp B&H | B&H (maliyetsiz) |\n|---|---|---|---|")
        for label, key, fmt in (
            ("Toplam getiri", "total_return", "{:+.1%}"),
            ("CAGR", "cagr", "{:+.1%}"),
            ("Sharpe", "sharpe", "{:.2f}"),
            ("Maks. DD", "max_drawdown", "{:.1%}"),
            ("Calmar", "calmar", "{:.2f}"),
        ):
            vals = [fmt.format(x[key]) for x in (m, perp, spot)]
            print(f"| {label} | " + " | ".join(vals) + " |")
        st = res.stability
        print(
            f"\nParametre kararlılığı: değişim oranı {st['switch_rate']:.2f}, "
            f"normalize sıçrama {st['mean_norm_jump']:.2f}, farklı parametre {st['n_unique']}"
            f"/{st['n_windows']} pencere"
        )
        print(
            f"DSR: {d.dsr:.4f} (N={d.n_trials}, SR/gün={d.sr:.4f}, SR0/gün={d.sr0:.4f}, "
            f"çarpıklık={d.skew:.2f}, basıklık={d.kurtosis:.1f}) -> "
            f"{'GEÇER' if d.passes else 'GEÇMEZ'} (eşik %95)"
        )
        print(
            f"PBO (CSCV, S={p.n_splits}, {p.n_combinations} kombinasyon, "
            f"{p.n_strategies} strateji): {p.pbo:.3f}; IS en iyisinin OOS zarar olasılığı "
            f"{p.prob_oos_loss:.3f}"
        )


if __name__ == "__main__":
    main()
