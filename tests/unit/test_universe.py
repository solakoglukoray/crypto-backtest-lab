"""G-14 evren seçimi (K-36): aylık ilk 20, 180 gün yaşı, hariç liste, lookahead yok."""

import numpy as np
import pandas as pd
import pytest

from kripto_lab import universe as uv


def _panel(n_days=400, symbols=("AUSDT", "BUSDT", "CUSDT"), start="2021-01-01", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_days, freq="1D", tz="UTC")
    data = rng.uniform(1e6, 1e7, (n_days, len(symbols)))
    return pd.DataFrame(data, index=idx, columns=list(symbols))


def test_selection_uses_only_past_30_days_volume():
    qv = _panel()
    qv["AUSDT"] = 1.0
    sel_date = pd.Timestamp("2021-09-01", tz="UTC")
    # seçimden ÖNCEKİ 30 gün: A dev hacim; seçim günü ve sonrası B dev hacim (görülmemeli)
    qv.loc[sel_date - pd.Timedelta(days=30) : sel_date - pd.Timedelta(days=1), "AUSDT"] = 1e12
    qv.loc[sel_date:, "BUSDT"] = 1e15
    out = uv.select_universe(qv, [sel_date], top_n=1, min_history_days=180)
    assert out[sel_date] == ["AUSDT"]


def test_lookahead_future_volume_change_does_not_alter_past_selections():
    qv = _panel(n_days=700, symbols=tuple(f"S{i}USDT" for i in range(30)), seed=3)
    dates = uv.month_starts("2021-08-01", "2022-10-01")
    base = uv.select_universe(qv, dates, top_n=20, min_history_days=180)
    cut = pd.Timestamp("2022-03-01", tz="UTC")
    future = qv.copy()
    rng = np.random.default_rng(9)
    future.loc[cut:] = rng.uniform(1, 1e9, future.loc[cut:].shape)  # gelecek tamamen değişir
    future.loc[cut + pd.Timedelta(days=40) :, "S0USDT"] = np.nan  # gelecekte delist
    changed = uv.select_universe(future, dates, top_n=20, min_history_days=180)
    for d in dates:
        if d <= cut:
            assert changed[d] == base[d], d


def test_min_history_180_days_from_first_candle():
    qv = _panel(n_days=500)
    qv.loc[: pd.Timestamp("2021-06-30", tz="UTC"), "CUSDT"] = np.nan  # C 2021-07-01'de listelendi
    qv["CUSDT"] *= 1000  # en büyük hacim
    early = pd.Timestamp("2021-12-01", tz="UTC")  # 153 gün
    late = pd.Timestamp("2022-01-01", tz="UTC")  # 184 gün
    out = uv.select_universe(qv, [early, late], top_n=1, min_history_days=180)
    assert out[early] != ["CUSDT"]
    assert out[late] == ["CUSDT"]


def test_data_gap_over_3_days_restarts_listing_age():
    qv = _panel(n_days=600)
    qv["CUSDT"] *= 1000
    qv.loc["2021-10-01":"2021-10-10", "CUSDT"] = np.nan  # 10 günlük kopma = yeni listeleme
    d = pd.Timestamp("2022-02-01", tz="UTC")  # kopmadan 114 gün sonra
    assert uv.select_universe(qv, [d], top_n=1, min_history_days=180)[d] != ["CUSDT"]
    qv2 = _panel(n_days=600)
    qv2["CUSDT"] *= 1000
    qv2.loc["2021-10-01":"2021-10-02", "CUSDT"] = np.nan  # 2 gün: kopma değil
    assert uv.select_universe(qv2, [d], top_n=1, min_history_days=180)[d] == ["CUSDT"]


def test_symbol_without_recent_volume_not_selected():
    qv = _panel(n_days=400)
    qv["AUSDT"] *= 1000
    qv.loc["2021-12-01":, "AUSDT"] = np.nan  # delist edildi
    d = pd.Timestamp("2022-01-01", tz="UTC")
    assert "AUSDT" not in uv.select_universe(qv, [d], top_n=2, min_history_days=180)[d]


def test_top_n_ranking_order_and_size():
    qv = _panel(n_days=300, symbols=tuple(f"S{i}USDT" for i in range(25)))
    for i in range(25):
        qv[f"S{i}USDT"] = float(i + 1)
    d = pd.Timestamp("2021-10-01", tz="UTC")
    out = uv.select_universe(qv, [d], top_n=20, min_history_days=180)[d]
    assert out == [f"S{i}USDT" for i in range(24, 4, -1)]


def test_excluded_symbols():
    names = [
        "BTCUSDT",
        "USDCUSDT",
        "BTCDOMUSDT",
        "ETHUSDT_230331",
        "AIAUSDTSETTLED",
        "ETHBUSD",
        "1000PEPEUSDC",
        "DEFIUSDT",
        "SOLUSDT",
    ]
    assert uv.eligible_names(names) == ["BTCUSDT", "SOLUSDT"]


def test_month_starts_and_holdout_guard():
    ds = uv.month_starts("2020-01-01", "2020-03-01")
    assert [f"{d:%Y-%m-%d}" for d in ds] == ["2020-01-01", "2020-02-01", "2020-03-01"]
    with pytest.raises(ValueError, match="holdout"):
        uv.month_starts("2025-10-01", "2025-12-01")


def test_volume_panel_rejects_holdout_rows():
    qv = _panel(n_days=10, start="2025-11-25")
    with pytest.raises(ValueError, match="holdout"):
        uv.select_universe(qv, [pd.Timestamp("2025-11-01", tz="UTC")], top_n=1)


def test_members_matrix_row_d_is_universe_of_next_day_month():
    days = pd.date_range("2021-01-30", periods=4, freq="1D", tz="UTC")
    uni = {
        pd.Timestamp("2021-01-01", tz="UTC"): ["AUSDT"],
        pd.Timestamp("2021-02-01", tz="UTC"): ["BUSDT"],
    }
    m = uv.members_matrix(uni, days, ["AUSDT", "BUSDT"])
    assert m["AUSDT"].tolist() == [True, False, False, False]  # 01-31 satırı = şubat evreni
    assert m["BUSDT"].tolist() == [False, True, True, True]


def test_members_matrix_missing_selection_month_raises():
    days = pd.date_range("2021-01-30", periods=40, freq="1D", tz="UTC")
    uni = {
        pd.Timestamp("2021-01-01", tz="UTC"): ["AUSDT"],
        pd.Timestamp("2021-03-01", tz="UTC"): ["AUSDT"],
    }  # şubat seçimi eksik (aradaki boşluk)
    with pytest.raises(ValueError, match="seçim"):
        uv.members_matrix(uni, days, ["AUSDT"])


def test_eligible_names_drop_non_ascii_symbols():
    """K-37 (j): ASCII dışı adlı semboller (2025-10 sonrası listelenen meme coinler; 2025-11-01'e
    kadar 180 gün şartını karşılayamaz) indirme anahtarı güvenlik kontrolünü geçmez."""
    assert uv.eligible_names(["BTCUSDT", "币安人生USDT"]) == ["BTCUSDT"]


def test_members_matrix_after_last_selection_is_empty_not_error():
    """Son günün kararı (d+1 = holdout ayı) panel dışında uygulanır: son seçimden sonraki ay boş
    evren; aradaki eksik ay HATA olmaya devam eder."""
    days = pd.date_range("2021-01-30", periods=3, freq="1D", tz="UTC")  # 01-31 -> şubat
    uni = {pd.Timestamp("2021-01-01", tz="UTC"): ["AUSDT"]}
    m = uv.members_matrix(uni, days, ["AUSDT"])
    assert m["AUSDT"].tolist() == [True, False, False]


def test_zero_volume_days_count_as_missing_for_selection():
    """K-37 (l): sıfır hacimli gün (delist sonrası / yer tutucu mum) eksik veri: son gün sıfır
    hacimli sembol seçilmez; >3 günlük sıfır hacim yaşı sıfırlar."""
    days = pd.date_range("2020-01-01", periods=400, freq="1D", tz="UTC")
    qv = pd.DataFrame({"AUSDT": 1e6, "BUSDT": 5e6, "CUSDT": 1e5}, index=days)
    qv.loc[days[-5] :, "BUSDT"] = 0.0  # delist: yer tutucu
    qv.loc[days[200] : days[230], "CUSDT"] = 0.0  # ticker yeniden kullanımı
    d = days[-1] + pd.Timedelta(days=1)
    sel = uv.select_universe(qv, [d], top_n=3)
    assert sel[d] == ["AUSDT"]
