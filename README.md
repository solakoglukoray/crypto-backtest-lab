# kripto-lab

A personal research lab for testing systematic trading strategies on Binance USDT-M perpetual
futures, built around strict anti-overfitting rules.

**Status: shelved (December 2026).** I tested 42 pre-registered strategies. None passed the
acceptance threshold, so no strategy went live. This README describes the lab and reports that
negative result as it is. No live orders were ever placed, and the code uses no API keys.

## What it does

- **Data pipeline:**
  - Downloads 1h klines and 1h mark-price klines from data.binance.vision, checking each file
    with SHA256.
  - Downloads funding history from the Binance API, filling API gaps from vision's monthly files.
  - Includes delisted symbols, so the results are survivorship-free.
  - Stores everything as UTC Parquet.
  - Handles data gaps by explicit rules; when a rule is exceeded, the pipeline raises an error
    instead of guessing.
- **Backtest engines:** a single-symbol engine and a multi-symbol portfolio engine.
  - Each bar's decision executes at the next bar's open, so the simulation cannot look ahead.
  - Costs: taker fee plus slippage.
  - Funding is charged at the real historical timestamps and rates. Variable funding intervals
    are supported.
  - Each position has its own isolated margin. Funding eats into that margin, and liquidation
    triggers on the mark-price high/low.
- **Experiment ledger:** every run is appended to `experiments/trials.csv`. The deflated Sharpe
  calculation takes its trial count from this ledger.

## Validation methodology

| Safeguard | What it does |
|---|---|
| Holdout lock | Data from 2025-12-01 to 2026-11-30 is hidden by the loader. Unlocking needs an explicit reason and is logged. The lock was never opened. |
| Pre-registration | Each strategy family, parameter grid and evaluation was written down before any run (`docs/BEYIN.md`, K-28 and K-36). Rules were not changed after seeing results. |
| Walk-forward | Rolling 24-month train / 6-month test / 6-month step, with a 7-day embargo. Parameters are chosen on training data only. |
| Deflated Sharpe Ratio | Bailey & López de Prado (2014). Accept only if DSR > 95%, with N = all registered trials. Tested against the paper's numerical example. |
| PBO (CSCV) | Probability of Backtest Overfitting, with S = 16 blocks on daily returns. |

## Findings

Out-of-sample period: 2022-01 to 2025-11. Fees, slippage, funding and liquidation are all
included.

| Experiment | Trials | Best OOS Sharpe | Best DSR | PBO |
|---|---|---|---|---|
| Single-symbol trend on BTC/ETH (TSMOM, Donchian, ensembles, funding filter) | 38 | 0.68 (BTC long/flat) vs 0.58 buy & hold | 0.446 | 0.870 |
| Top-20 volume universe trend portfolio (146 symbols incl. delisted) | 4 | −0.09 | 0.044 | 0.955 |

**No candidate passed the 95% DSR threshold.**

- **BTC long/flat:** the best candidate cut max drawdown from −67% to −26%. Its higher Sharpe
  (0.68 vs 0.58) was not statistically distinguishable from luck.
- **Funding:** in 2020–2025 it was a persistent cost on long positions. A 1x BTC perpetual
  buy-and-hold with no margin top-ups was eventually liquidated, because funding payments
  drained its isolated margin. Cumulative funding exceeded the starting capital.
- **Altcoins:** a diversified altcoin portfolio lost money out-of-sample while BTC gained.
- **Leverage:** it amplified costs and liquidation risk, not edge.
- **Full-period numbers:** they looked convincing (for example, 2020–21 bull-market returns).
  The out-of-sample split and the multiple-testing correction are what exposed them.

Full write-up, in Turkish: [`docs/SONUC.md`](docs/SONUC.md). Detailed reports are in
[`docs/arastirma/`](docs/arastirma/).

## Project layout

```
src/kripto_lab/
  data/         download pipeline, checksum-verified cache, loader with holdout lock, funding checks
  backtest/     single-symbol engine, portfolio engine, metrics, trial ledger
  strategies/   time-series momentum, Donchian, cross-sectional trend portfolio
  validation/   walk-forward, deflated Sharpe ratio, PBO (CSCV)
  universe.py   point-in-time universe selection (no lookahead)
scripts/        data download and experiment runners (G-04, G-14)
tests/          unit tests (synthetic data) and real-data tests (skipped if data/ is absent)
docs/           decision log (BEYIN.md), tasks, results
```

## Setup and tests

Requires Python 3.11+. The commands below are for Windows (PowerShell).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

.\.venv\Scripts\python.exe -m pytest tests\unit                       # unit tests
.\.venv\Scripts\python.exe -m pytest tests\unit --cov=kripto_lab      # with coverage
.\.venv\Scripts\python.exe -m ruff check src tests scripts            # lint
.\.venv\Scripts\python.exe scripts\download_data.py                   # fetch BTC/ETH data into data/
```

Market data is not included in the repository; `data/` is git-ignored. Tests that need real
data are skipped when it is missing.

## Tech

Python 3.12, pandas, NumPy, SciPy, PyArrow (Parquet), requests, pytest, pytest-cov, Ruff.

## Disclaimer

This is a research project, not investment advice. It found no profitable strategy and makes
no claim of one.
