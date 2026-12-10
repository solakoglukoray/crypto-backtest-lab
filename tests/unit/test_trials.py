import csv

import pytest

from kripto_lab.backtest import trials


def _rec(**kw):
    base = dict(
        kind="backtest",
        strategy="s",
        symbol="BTCUSDT",
        params={"b": 2, "a": 1},
        data_start="2020-01-01",
        data_end="2020-02-01",
        n_bars=10,
        leverage=1.0,
        sharpe=1.23456,
        max_drawdown=-0.1,
        n_trades=3,
        total_return=0.2,
        cagr=0.1,
        calmar=1.0,
        bankrupt=False,
    )
    base.update(kw)
    return base


def test_append_creates_header_and_rows(tmp_path):
    path = tmp_path / "t.csv"
    trials.append_trial(_rec(), path)
    trials.append_trial(_rec(strategy="s2"), path)
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["strategy"] for r in rows] == ["s", "s2"]
    assert rows[0]["params"] == '{"a": 1, "b": 2}'  # deterministik JSON
    assert rows[0]["timestamp_utc"].endswith("+00:00")
    assert trials.count_trials(path) == 2


def test_count_trials_missing_file(tmp_path):
    assert trials.count_trials(tmp_path / "yok.csv") == 0


def test_refuses_foreign_header(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        trials.append_trial(_rec(), path)


def test_missing_required_field_rejected(tmp_path):
    rec = _rec()
    del rec["sharpe"]
    with pytest.raises(KeyError):
        trials.append_trial(rec, tmp_path / "t.csv")
