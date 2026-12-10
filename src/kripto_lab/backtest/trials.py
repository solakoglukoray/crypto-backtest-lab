"""K-09 deneme defteri: her backtest/walk-forward çalıştırması experiments/trials.csv'ye eklenir.

Satır sayısı, Deflated Sharpe Ratio'daki toplam deneme sayısıdır (G-03).

D-20: `bankrupt` sütunu eklendi. Eski başlıklı defter `migrate_ledger` ile taşınır: eski
satırlar korunur, `bankrupt` boş kalır (= bilinmiyor; o koşular iflas bilgisini kaydetmedi).
"""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from pathlib import Path

from kripto_lab.data.fsutil import atomic_write_bytes

LEGACY_FIELDS = [
    "timestamp_utc",
    "kind",
    "strategy",
    "symbol",
    "params",
    "data_start",
    "data_end",
    "n_bars",
    "leverage",
    "sharpe",
    "max_drawdown",
    "n_trades",
    "total_return",
    "cagr",
    "calmar",
]
FIELDS = [*LEGACY_FIELDS, "bankrupt"]


def append_trial(record: dict, path: Path) -> None:
    row = {"timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    for f in FIELDS[1:]:
        row[f] = record[f]  # eksik alan -> KeyError (sessiz boş bırakma yok)
    row["params"] = json.dumps(record["params"], sort_keys=True, default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open(encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh), [])
        if header == LEGACY_FIELDS:
            raise ValueError(
                f"{path} eski başlıklı (bankrupt sütunu yok); önce trials.migrate_ledger(path)"
            )
        if header != FIELDS:
            raise ValueError(f"{path} başlığı beklenenden farklı: {header}")
        new = False
    else:
        new = True
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def count_trials(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8", newline="") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def migrate_ledger(path: Path) -> int:
    """Eski başlıklı defteri yeni başlığa taşır (atomik). Taşındıysa 1, zaten günceldiyse 0.
    Tanınmayan başlık hata verir."""
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        rows = list(reader)
    if header == FIELDS:
        return 0
    if header != LEGACY_FIELDS:
        raise ValueError(f"{path} başlığı tanınmıyor, taşınamaz: {header}")
    if any(len(r) != len(LEGACY_FIELDS) for r in rows):
        raise ValueError(f"{path}: sütun sayısı başlıkla uyuşmayan satır var")
    buf = io.StringIO(newline="")
    w = csv.writer(buf)  # varsayılan satır sonu \r\n (DictWriter ile aynı)
    w.writerow(FIELDS)
    w.writerows([*r, ""] for r in rows)
    atomic_write_bytes(path, buf.getvalue().encode("utf-8"))
    return 1
