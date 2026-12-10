# kripto-lab

A personal research lab for testing systematic trading strategies on Binance USDT-M perpetual
futures, built around strict anti-overfitting rules.

**Status: shelved (December 2026).** 42 pre-registered strategies were tested and none passed
the acceptance threshold, so no strategy went live. This README describes the lab and states
that negative result plainly. No live orders were ever placed, and the code uses no API keys.

## What it does

### Data pipeline

- Downloads 1h klines and 1h mark-price klines from data.binance.vision. Each file is verified
  with SHA256.
- Downloads funding history from the Binance API and fills API gaps from vision's monthly
  files.
- Stores everything as UTC Parquet.
- Fills data gaps only by explicit rules. When a gap exceeds the rule, the pipeline raises an
  error instead of guessing.

**Survivorship-free.** Delisted symbols stay in the data. Universe selection uses only data
available before each selection date. A delisted symbol's position is closed at its last real
bar. Frozen zero-volume placeholder candles after a delisting count as missing data.

Tests:
- `tests/unit/test_universe.py`
  - `test_lookahead_future_volume_change_does_not_alter_past_selections`
  - `test_zero_volume_days_count_as_missing_for_selection`
- `tests/unit/test_portfolio_engine.py`: `test_delisted_symbol_position_closed_at_last_bar`
- `tests/unit/test_pipeline_download.py`:
  `test_g14_daily_klines_include_daily_files_for_months_without_monthly`

### Backtest engines

There is a single-symbol engine and a multi-symbol portfolio engine.

**No lookahead.** A decision made at bar *t*'s close executes at bar *t+1*'s open.

Tests:
- `tests/unit/test_engine.py`: `test_equity_up_to_t_independent_of_future_positions_and_prices`
- `tests/unit/test_trend.py`: `test_positions_no_lookahead`
- `tests/unit/test_xsec_trend.py`: `test_no_lookahead_future_prices_do_not_change_past_targets`
- `tests/unit/test_demo_sma.py`: `test_no_lookahead_future_prices_do_not_change_past_signal`

**Costs.** Every trade pays the taker fee plus slippage. Fees follow Binance's default VIP 0
tier: taker 0.05%, maker 0.02%.

**Funding.** Funding is charged at the real historical timestamps and rates. The 8h interval is
not assumed: 4h and 1h intervals, and changes over time, are supported. Missing funding stamps
raise an error.

Tests (`tests/unit/test_portfolio_engine.py`):
- `test_missing_funding_while_holding_raises`
- `test_missing_single_4h_funding_stamp_while_holding_raises`
- `test_funding_interval_change_4h_to_8h_is_not_missing`

**Liquidation.** Each position has its own isolated margin:
- funding paid drains the margin, and funding received adds to it;
- liquidation triggers on the mark-price high/low, not on the last price;
- the remaining margin is lost in full on liquidation.

Tests:
- `tests/unit/test_engine.py`
  - `test_3x_long_liquidated_when_mark_drops_34pct`
  - `test_last_price_touches_liquidation_but_mark_does_not`
  - `test_d3_positive_funding_drains_margin_and_liquidates_earlier`
  - `test_liquidation_never_leaves_negative_equity_with_fees`
- `tests/unit/test_portfolio_engine.py`:
  `test_liquidation_on_mark_with_isolated_margin_only_loses_that_margin`

### Experiment ledger

Every run is appended to `experiments/trials.csv`. The Deflated Sharpe Ratio takes its trial
count from this ledger.

## Validation methodology

| Safeguard | What it does |
|---|---|
| Holdout lock | The loader hides data from 2025-12-01 to 2026-11-30. Unlocking needs an explicit reason and is logged. The lock was never opened. |
| Pre-registration | Each strategy family, parameter grid and evaluation was written down before any run (`docs/BEYIN.md`, K-28 and K-36). Rules were not changed after the results were seen. |
| Walk-forward | Rolling windows: 24-month train, 6-month test, 6-month step, with a 7-day embargo. Parameters are chosen on training data only. |
| Deflated Sharpe Ratio | Bailey & López de Prado (2014). A strategy is accepted only if DSR > 95%, with N = all registered trials. Tested against the paper's numerical example. |
| PBO (CSCV) | Probability of Backtest Overfitting, with S = 16 blocks on daily returns. |

## Results

The out-of-sample period is 2022-01 to 2025-11. Fees, slippage, funding and liquidation are all
included.

| Experiment | Trials | Best OOS Sharpe | Best DSR | PBO |
|---|---|---|---|---|
| Single-symbol trend on BTC/ETH (TSMOM, Donchian, ensembles, funding filter) | 38 | 0.68 (BTC long/flat) vs 0.58 buy & hold | 0.446 | 0.870 |
| Top-20 volume universe trend portfolio (146 symbols incl. delisted) | 4 | −0.09 | 0.044 | 0.955 |

### Final results summary

1. **No candidate passed.** None of the 42 pre-registered trials passed the 95% DSR threshold.
   The project was shelved rather than taken live.
2. **The best candidate is not proven.** BTC long/flat trend (ensemble TSMOM with a funding
   filter) had out-of-sample Sharpe 0.68 vs 0.58 for buy & hold, and max drawdown −26% vs −67%.
   It behaves like a de-risked way to hold BTC, but its DSR of 0.446 means the edge is not
   statistically established.
3. **The diversified portfolio lost money.** The top-20 volume universe portfolio lost money
   out of sample (Sharpe −0.09 to −0.17). An always-long version of the same universe returned
   −8.2% a year while BTC returned +18.4%. In 2022–2025, altcoins lagged BTC badly.
4. **Funding is a structural cost for longs.** Even a 1x long perpetual with no margin top-ups
   was liquidated; see the next section.
5. **Leverage amplified costs, not edge.** Volatility-targeted buy & hold did worse than plain
   buy & hold. The best risk-adjusted candidates averaged below 1x exposure.
6. **Full-period numbers misled.** They looked convincing; for example, the universe portfolio
   had full-period Sharpe 0.52, all of it from the 2020–21 bull market. Only the out-of-sample
   split and the multiple-testing correction exposed this.

### Funding and liquidation, in numbers

**Setup.** A 1x long perpetual opened in 2020-01, with isolated margin and no top-ups.

**Cumulative funding.** From 2020-01 until both positions were liquidated on 2022-06-18,
cumulative funding paid was:
- BTC: **2.57×** starting capital;
- ETH: **7.65×** starting capital.

Funding is charged on notional, and notional grew with the price, so the payments outgrew the
original capital.

**BTC yearly funding** (sum of rates):

| 2020 | 2021 | 2022 |
|---|---|---|
| +17.2% | +30.6% | +4.2% |

The rate was positive at 86%, 93% and 78% of stamps, respectively.

**Independent check.** `scripts/verify_funding_k27.py` recomputes these figures without the
backtest engine. It matches the engine within 0.000% using mark prices, and within 0.015% using
last prices.

The full write-up, in Turkish, is [`docs/SONUC.md`](docs/SONUC.md).

## Repository map

| Path | Contents |
|---|---|
| `docs/BEYIN.md` | Decision log: every rule and decision as `K-xx`, with reason and date (Turkish) |
| `docs/GOREVLER.md` | Task list: `G-xx` items, completed and deferred (Turkish) |
| `docs/SONUC.md` | Final report (Turkish) |
| `docs/arastirma/` | Detailed research reports per experiment (G-04, G-14) |
| `experiments/trials.csv` | Trial ledger used for the DSR trial count |
| `src/kripto_lab/data/` | Download pipeline, checksum-verified cache, loader with holdout lock, funding checks |
| `src/kripto_lab/backtest/` | Single-symbol engine, portfolio engine, metrics, trial ledger |
| `src/kripto_lab/strategies/` | Time-series momentum, Donchian, cross-sectional trend portfolio |
| `src/kripto_lab/validation/` | Walk-forward, Deflated Sharpe Ratio, PBO (CSCV) |
| `src/kripto_lab/universe.py` | Point-in-time universe selection |
| `scripts/` | Data download, experiment runners (G-04, G-14), funding verification |
| `tests/` | Unit tests (synthetic data) and real-data tests (skipped if `data/` is absent) |

## Setup and tests

Uses Python 3.12. Pick your shell.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

.\.venv\Scripts\python.exe -m pytest tests\unit                       # unit tests
.\.venv\Scripts\python.exe -m pytest tests\unit --cov=kripto_lab      # with coverage
.\.venv\Scripts\python.exe -m ruff check src tests scripts            # lint
```

**macOS / Linux (bash)**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"

.venv/bin/python -m pytest tests/unit                       # unit tests
.venv/bin/python -m pytest tests/unit --cov=kripto_lab      # with coverage
.venv/bin/python -m ruff check src tests scripts            # lint
```

## Downloading data

Market data is not in the repository; `data/` is git-ignored. The unit tests need no data.
Tests in `tests/data` are skipped when the data is missing.

| Step | PowerShell | bash |
|---|---|---|
| BTC/ETH (G-01 – G-04) | `.\.venv\Scripts\python.exe scripts\download_data.py` | `.venv/bin/python scripts/download_data.py` |
| Full universe (G-14) | `.\.venv\Scripts\python.exe scripts\g14_data.py daily universe hourly disk` | `.venv/bin/python scripts/g14_data.py daily universe hourly disk` |

**Disk and time.**
- The full G-14 universe needs **about 1.2 GB** of disk: daily klines for ~920 symbols, plus 1h
  klines, mark prices and funding for the 146 symbols that ever entered the universe, plus the
  verified zip cache.
- On one home connection it took **roughly 25 minutes**: about 5 minutes for the daily stage
  and 20 minutes for the hourly stage.
- The BTC/ETH-only download is a small fraction of that.

Downloads are cached and checksum-verified, so re-running only fetches what is missing.

## Tech

Python 3.12, pandas, NumPy, SciPy, PyArrow (Parquet), requests, pytest, pytest-cov, Ruff.

## License

MIT, see [`LICENSE`](LICENSE).

## Disclaimer

This is a research project, not investment advice. It found no profitable strategy and makes
no claim of one.
