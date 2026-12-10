"""Rapor tablosu yardımcıları (D-19): NaN, +inf, −inf ve eksik değer ayrı gösterilir."""

from __future__ import annotations

import math

MISSING = "—"


def fmt_cell(value: object, fmt: str) -> str:
    """None -> "—", NaN -> "NaN", +inf -> "∞", -inf -> "−∞", aksi halde `fmt`."""
    if value is None:
        return MISSING
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "∞" if value > 0 else "−∞"
    return fmt.format(value)
