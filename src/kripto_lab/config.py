"""Proje genelinde sabitler ve yollar. Kararlar: docs/BEYIN.md (K-01..K-12)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("KRIPTO_DATA_DIR", PROJECT_ROOT / "data"))
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
TRIALS_PATH = EXPERIMENTS_DIR / "trials.csv"
# Demo/gösterim denemeleri gerçek deneme defterine karışmaz (G-03 d)
DEMO_TRIALS_PATH = EXPERIMENTS_DIR / "demo_trials.csv"
HOLDOUT_AUDIT_PATH = EXPERIMENTS_DIR / "holdout_unlocks.csv"
KNOWN_GAPS_PATH = PROJECT_ROOT / "config" / "known_gaps.json"

# K-01
SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
HISTORY_START = pd.Timestamp("2020-01-01", tz="UTC")

# K-08: kilitli son dönem [HOLDOUT_START, HOLDOUT_END)
HOLDOUT_START = pd.Timestamp("2025-12-01", tz="UTC")
HOLDOUT_END = pd.Timestamp("2026-12-01", tz="UTC")

# K-05 (ücretler AÇIK SORU: doğrulanacak)
TAKER_FEE = 0.0005
MAKER_FEE = 0.0002
SLIPPAGE_BPS = 2.0

# G-02 varsayılan bakım marjı oranı (izole marjin)
MAINTENANCE_MARGIN_RATE = 0.005

# D-4: likidasyonda kalan (bakım) marjın kesilen oranı. 1.0 = kalan marjın tamamı kaybedilir
# (en temkinli). AÇIK SORU: Binance'in güncel likidasyon ücreti kuralına göre doğrulanacak.
LIQUIDATION_FEE_RATE = 1.0

# K-12: funding aralığı sabit değildir; izin verilen aralıklar (saat)
ALLOWED_FUNDING_INTERVALS_H: frozenset[int] = frozenset({1, 2, 4, 8})

# D-12: tüm yıllıklandırma 365.25 günlük yıl (kripto 7/24 işlem görür)
DAYS_PER_YEAR = 365.25
HOURS_PER_YEAR = DAYS_PER_YEAR * 24
