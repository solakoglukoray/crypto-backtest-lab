"""K-27 doğrulaması: perp B&H'nin ödediği funding'i motordan BAĞIMSIZ hesaplar.

Sade hesap: 1x long, bar 1 (2020-01-01 01:00) açılışında Q = 1 / açılış fiyatı adet alınır.
Her funding damgasında ödeme = funding_rate × o anki mark price × Q. Toplam, motorun
likidasyona kadar raporladığı funding ile karşılaştırılır (fark > %1 ise neden aranır).
İki mark kaynağı: (a) fundingRate API'sinin markPrice alanı, (b) 1h mark kline açılışı
(motorun kullandığı), (c) 1h last-price açılışı (duyarlılık). (a) 2020–2022'de API'de boş.
Ayrıca BTC'nin 2020/2021/2022 yıllık ortalama funding oranı.

Kullanım (PowerShell):  .\\.venv\\Scripts\\python.exe scripts\\verify_funding_k27.py
"""

from __future__ import annotations

import pandas as pd

from kripto_lab import config
from kripto_lab.backtest.engine import simulate
from kripto_lab.data import loader

TOLERANCE = 0.01


def independent_funding(symbol: str, until: pd.Timestamp) -> dict[str, float]:
    bars = loader.load_klines(symbol)
    mark = loader.load_klines(symbol, kind="mark")
    fund = loader.load_funding(symbol)
    entry_time = bars.index[1]
    qty = 1.0 / float(bars["open"].iloc[1])
    f = fund[(fund.index > entry_time) & (fund.index <= until)]
    api_mark = pd.to_numeric(f["mark_price"], errors="coerce")
    kline_mark = mark["open"].reindex(f.index)
    last_open = bars["open"].reindex(f.index)
    return {
        "sum_last_open": float((f["funding_rate"] * last_open * qty).sum()),
        "n_stamps": len(f),
        "qty": qty,
        "api_mark_missing": int(api_mark.isna().sum()),
        "sum_api_mark": float((f["funding_rate"] * api_mark * qty).sum()),
        "sum_kline_mark": float((f["funding_rate"] * kline_mark * qty).sum()),
    }


def engine_funding(symbol: str) -> tuple[float, pd.Timestamp | None]:
    bars = loader.load_klines(symbol)
    mark = loader.load_klines(symbol, kind="mark").reindex(bars.index)
    sim = simulate(
        bars, mark, pd.Series(1.0, index=bars.index), funding=loader.load_funding(symbol)
    )
    liq = sim.ledger.index[sim.ledger["liquidated"]]
    return float(sim.ledger["funding"].sum()), (liq[0] if len(liq) else None)


def yearly_funding(symbol: str) -> pd.DataFrame:
    fund = loader.load_funding(symbol)
    g = fund["funding_rate"].groupby(fund.index.year)
    years = g.size().index
    span_years = pd.Series(
        [
            (
                min(pd.Timestamp(f"{y + 1}-01-01", tz="UTC"), config.HOLDOUT_START)
                - pd.Timestamp(f"{y}-01-01", tz="UTC")
            )
            / pd.Timedelta(days=config.DAYS_PER_YEAR)
            for y in years
        ],
        index=years,
    )
    return pd.DataFrame(
        {
            "n": g.size(),
            "mean_per_stamp": g.mean(),
            "annualized_sum": g.sum() / span_years,
            "share_positive": g.apply(lambda s: (s > 0).mean()),
        }
    )


def main() -> None:
    for symbol in config.SYMBOLS:
        eng, liq_time = engine_funding(symbol)
        until = liq_time if liq_time is not None else config.HOLDOUT_START
        ind = independent_funding(symbol, until)
        print(f"\n### {symbol} — likidasyon: {liq_time}")
        print(
            f"Q = {ind['qty']:.6g} adet, damga sayısı {ind['n_stamps']}, "
            f"API markPrice eksik {ind['api_mark_missing']}"
        )
        for label, key in (
            ("API markPrice", "sum_api_mark"),
            ("mark kline açılış", "sum_kline_mark"),
            ("last-price açılış", "sum_last_open"),
        ):
            if key == "sum_api_mark" and ind["api_mark_missing"] == ind["n_stamps"]:
                print(f"  bağımsız ({label}): VERİ YOK (alan boş)")
                continue
            diff = ind[key] / eng - 1.0
            flag = "OK" if abs(diff) <= TOLERANCE else "FARK > %1"
            print(f"  bağımsız ({label}): {ind[key]:.4f}x | motor: {eng:.4f}x")
            print(f"    fark {diff:+.3%} {flag}")
    print("\n### BTCUSDT yıllık funding (8 saatlik damga başına ortalama ve yıllık toplam)")
    yf = yearly_funding("BTCUSDT")
    print("| Yıl | Damga | Ort. oran / damga | Yıllık toplam | Pozitif oran payı |")
    print("|---|---|---|---|---|")
    for year, r in yf.loc[[2020, 2021, 2022]].iterrows():
        print(
            f"| {year} | {int(r.n)} | {r.mean_per_stamp:.4%} | {r.annualized_sum:+.1%} | "
            f"{r.share_positive:.0%} |"
        )


if __name__ == "__main__":
    main()
