"""G-14 veri hazırlığı (K-36). Holdout KİLİTLİ.

Aşamalar:
  daily     tüm USDT-M USDT kotlu perpetual'ların günlük (1d) mumları (holdout öncesi aylar)
  universe  her ay başı (2020-01 – 2025-11) hacimce ilk 20 -> data/universe/g14_universe.csv
  hourly    evrene hiç girmiş her sembol: 1h kline, 1h mark, funding (mevcut hat, SHA256)
  disk      data/ altındaki disk kullanımı

Kullanım:  .\\.venv\\Scripts\\python.exe scripts\\g14_data.py daily universe hourly disk
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from kripto_lab import config, universe
from kripto_lab.data import binance_vision as bv
from kripto_lab.data import loader, pipeline
from kripto_lab.data.http import make_session

log = logging.getLogger("g14_data")
UNIVERSE_DIR = config.DATA_DIR / "universe"
UNIVERSE_PATH = UNIVERSE_DIR / "g14_universe.csv"
SYMBOLS_PATH = UNIVERSE_DIR / "um_usdt_symbols.json"
FIRST_SELECTION, LAST_SELECTION = "2020-01-01", "2025-11-01"
SYMBOL_WORKERS = 16
HOURLY_WORKERS = 6


def all_symbols() -> list[str]:
    with pipeline.per_thread(make_session) as session:
        names = bv.list_prefixes(f"{bv.UM}/monthly/klines/", session())
    eligible = universe.eligible_names(names)
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    SYMBOLS_PATH.write_text(json.dumps({"all": sorted(names), "eligible": eligible}), "utf-8")
    log.info("S3'te %d sembol klasörü; USDT kotlu uygun %d", len(names), len(eligible))
    return eligible


def stage_daily() -> None:
    symbols = all_symbols()
    empty, failed = [], {}
    with ThreadPoolExecutor(max_workers=SYMBOL_WORKERS) as ex:
        futs = {
            ex.submit(pipeline.download_daily_klines, s, make_session, config.DATA_DIR): s
            for s in symbols
        }
        for i, fut in enumerate(as_completed(futs), 1):
            s = futs[fut]
            try:
                rep = fut.result()
            except Exception as exc:  # sembol bazında hata: hepsi sonunda raporlanır
                failed[s] = repr(exc)
                continue
            if not rep.get("files"):
                empty.append(s)
            if i % 50 == 0:
                log.info("günlük mumlar: %d/%d", i, len(symbols))
    log.info("günlük: %d sembol, holdout öncesi dosyası olmayan %d", len(symbols), len(empty))
    if failed:
        raise RuntimeError(f"{len(failed)} sembolde indirme hatası: {failed}")


def volume_panel() -> pd.DataFrame:
    eligible = json.loads(SYMBOLS_PATH.read_text("utf-8"))["eligible"]
    cols = {}
    for s in eligible:
        path = loader.daily_kline_path(s)
        if path.exists():
            cols[s] = loader.load_daily_klines(s)["quote_volume"]
    return pd.DataFrame(cols).sort_index()


def stage_universe() -> None:
    qv = volume_panel()
    dates = universe.month_starts(FIRST_SELECTION, LAST_SELECTION)
    sel = universe.select_universe(qv, dates)
    rows = [
        {"date": d.date().isoformat(), "rank": r + 1, "symbol": s}
        for d, syms in sel.items()
        for r, s in enumerate(syms)
    ]
    pd.DataFrame(rows).to_csv(UNIVERSE_PATH, index=False)
    union = sorted({r["symbol"] for r in rows})
    sizes = pd.Series({d: len(v) for d, v in sel.items()})
    log.info(
        "evren: %d seçim, birleşim %d sembol, ay başına %d–%d sembol",
        len(sel),
        len(union),
        sizes.min(),
        sizes.max(),
    )
    log.info("birleşim: %s", union)


def universe_union() -> list[str]:
    return sorted(pd.read_csv(UNIVERSE_PATH)["symbol"].unique())


def _hourly_one(symbol: str) -> dict:
    out = {}
    for kind in ("klines", "mark"):
        rep = pipeline.download_klines(symbol, kind, make_session, config.DATA_DIR)
        out[kind] = {k: rep[k] for k in ("rows", "missing_hours", "start", "end")}
    rep_f = pipeline.download_funding(symbol, make_session, config.DATA_DIR)
    out["funding"] = {k: rep_f[k] for k in ("rows", "start", "end")}
    return out


def stage_hourly() -> None:
    symbols = universe_union()
    failed = {}
    with ThreadPoolExecutor(max_workers=HOURLY_WORKERS) as ex:
        futs = {ex.submit(_hourly_one, s): s for s in symbols}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                log.info("%s: %s", s, fut.result())
            except Exception as exc:
                failed[s] = repr(exc)
                log.error("%s: %r", s, exc)
    if failed:
        raise RuntimeError(f"{len(failed)} sembolde 1h veri hatası: {failed}")


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def stage_disk() -> None:
    root = config.DATA_DIR
    parts = {p.name: _size(p) for p in sorted(root.iterdir()) if p.is_dir()}
    total = sum(parts.values())
    for name, size in parts.items():
        log.info("disk %-10s %8.1f MB", name, size / 1e6)
    log.info("disk TOPLAM %.1f MB", total / 1e6)


STAGES = {
    "daily": stage_daily,
    "universe": stage_universe,
    "hourly": stage_hourly,
    "disk": stage_disk,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=list(STAGES))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for stage in args.stages:
        STAGES[stage]()


if __name__ == "__main__":
    main()
