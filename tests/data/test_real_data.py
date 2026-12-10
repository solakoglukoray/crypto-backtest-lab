"""G-01 gerçek veri testleri. data/ altında veri yoksa atlanır (`python scripts/download_data.py`)."""

import json

import pandas as pd
import pytest

from kripto_lab import config
from kripto_lab.data import loader, quality

pytestmark = pytest.mark.data

SYMBOLS = config.SYMBOLS
KINDS = ("klines", "mark")


def _require(path):
    if not path.exists():
        pytest.skip(f"veri yok: {path}")


def _known_gaps(symbol, kind):
    if not config.KNOWN_GAPS_PATH.exists():
        return []
    data = json.loads(config.KNOWN_GAPS_PATH.read_text(encoding="utf-8"))
    return data.get(f"{symbol}:{kind}", [])


@pytest.fixture(scope="module", params=[(s, k) for s in SYMBOLS for k in KINDS], ids=str)
def bars(request):
    symbol, kind = request.param
    _require(loader.kline_path(symbol, kind))
    return symbol, kind, loader.load_klines(symbol, kind=kind)


@pytest.fixture(scope="module", params=SYMBOLS)
def funding_df(request):
    _require(loader.funding_path(request.param))
    return loader.load_funding(request.param)


def test_starts_at_history_start(bars):
    _, _, df = bars
    assert df.index.min() == config.HISTORY_START


def test_no_duplicate_bars(bars):
    _, _, df = bars
    assert quality.duplicate_index(df).empty


def test_no_unexpected_gaps(bars):
    symbol, kind, df = bars
    gaps = quality.unexpected_gaps(quality.find_gaps(df, "1h"), _known_gaps(symbol, kind))
    assert gaps.empty, f"beklenmeyen boşluklar ({symbol} {kind}):\n{gaps.to_string()}"


def test_ohlc_consistent(bars):
    symbol, kind, df = bars
    v = quality.ohlc_violations(df)
    assert v.empty, f"OHLC tutarsız ({symbol} {kind}):\n{v.head(20).to_string()}"


def test_funding_no_duplicates(funding_df):
    assert quality.duplicate_index(funding_df).empty


def test_funding_stamps_on_the_hour(funding_df):
    assert quality.off_hour_stamps(funding_df).empty
    # Ham damgalar tam saatten en fazla 1 dakika sapabilir (normalize edilmeden önce)
    assert funding_df["offset_ms"].abs().max() < 60_000


def test_funding_intervals_in_allowed_set(funding_df):
    v = quality.funding_interval_violations(funding_df)
    assert v.empty, f"izin dışı funding aralıkları (saat):\n{v.to_string()}"


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_holdout_lock_hides_everything_from_2025_12_01(symbol):
    path = loader.kline_path(symbol, "klines")
    _require(path)
    raw = pd.read_parquet(path)
    assert raw.index.max() >= config.HOLDOUT_START, "ham veri holdout dönemini içermeli"
    for kind in KINDS:
        assert loader.load_klines(symbol, kind=kind).index.max() < config.HOLDOUT_START
    assert loader.load_funding(symbol).index.max() < config.HOLDOUT_START
    if loader.metrics_path(symbol).exists():
        assert loader.load_metrics(symbol).index.max() < config.HOLDOUT_START
