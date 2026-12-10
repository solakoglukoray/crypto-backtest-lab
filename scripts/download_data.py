"""G-01: BTCUSDT/ETHUSDT 1h kline + 1h mark price + funding + metrics indir.

Kullanım (PowerShell):  .\\.venv\\Scripts\\python.exe scripts\\download_data.py
Ham zip'ler data/raw/ altında önbelleklenir; tekrar çalıştırmak yalnızca eksikleri indirir.
"""

from __future__ import annotations

import argparse
import logging
import re

from kripto_lab import config
from kripto_lab.data import pipeline
from kripto_lab.data.http import make_session

log = logging.getLogger("download")
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{3,20}$")


def _symbol(value: str) -> str:
    if not _SYMBOL_RE.match(value):
        raise argparse.ArgumentTypeError(f"geçersiz sembol: {value!r}")
    return value


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", type=_symbol, default=list(config.SYMBOLS))
    ap.add_argument("--skip-metrics", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data_dir = config.DATA_DIR
    for symbol in args.symbols:
        for kind in ("klines", "mark"):
            log.info(
                "%s %s: %s",
                symbol,
                kind,
                pipeline.download_klines(symbol, kind, make_session, data_dir),
            )
        log.info(
            "%s funding: %s", symbol, pipeline.download_funding(symbol, make_session, data_dir)
        )
        if not args.skip_metrics:
            log.info(
                "%s metrics: %s", symbol, pipeline.download_metrics(symbol, make_session, data_dir)
            )
    info = pipeline.download_funding_info(make_session, data_dir)
    sel = info[info["symbol"].isin(args.symbols)] if not info.empty else info
    log.info("fundingInfo (ayarlanmış semboller, %d toplam): %s", len(info), sel.to_dict("records"))


if __name__ == "__main__":
    main()
