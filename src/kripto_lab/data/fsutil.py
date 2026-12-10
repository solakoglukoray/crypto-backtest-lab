"""Atomik dosya yazımı (D-10).

Geçici dosya adı hedefle aynı klasörde, süreç kimliği + rastgele ek taşır: aynı dosyayı yazan
iki süreç/iş parçacığı birbirinin geçici dosyasını ezemez. Hata olursa geçici dosya silinir.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def unique_tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp")


def _atomic(path: Path, write: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp(path)
    try:
        write(tmp)
        tmp.replace(path)
    except BaseException:
        _discard(tmp)
        raise


def _discard(tmp: Path) -> None:
    """Geçici dosyayı sil; yoksa sorun değil. Başka hata (kilit/izin) LOGLANIR ama asıl hatayı
    örtmemek için yükseltilmez (D-21)."""
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.warning("geçici dosya silinemedi, elle temizlenmeli: %s (%s)", tmp, exc)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    _atomic(path, lambda tmp: tmp.write_bytes(data))


def atomic_save_parquet(df: pd.DataFrame, path: Path) -> None:
    _atomic(path, df.to_parquet)
