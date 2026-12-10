"""Yeniden denemeli basit HTTP GET (yalnızca public uç noktalar; anahtar yok)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import requests

log = logging.getLogger(__name__)

RETRY_STATUSES = frozenset({418, 429, 500, 502, 503, 504})
DEFAULT_TIMEOUT_S = 30
USER_AGENT = "kripto-lab/0.1 (research)"
MAX_WAIT_S = 120.0


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def get_with_retry(
    session: Any,
    url: str,
    params: dict | None = None,
    max_retries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """GET; 418/429/5xx ve bağlantı hatalarında üstel bekleme ile tekrar dener.

    Son denemede de başarısızsa istisna yükseltir (sessiz yutma yok).
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, params=params, timeout=DEFAULT_TIMEOUT_S)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            wait = 2.0**attempt
        else:
            if resp.status_code not in RETRY_STATUSES:
                resp.raise_for_status()
                return resp
            wait = _retry_after(resp.headers.get("Retry-After"), attempt)
            last_exc = RuntimeError(f"HTTP {resp.status_code} {url}")
        if attempt < max_retries:
            wait = min(wait, MAX_WAIT_S)
            log.warning("GET %s başarısız (%s), %.1fs sonra tekrar", url, last_exc, wait)
            sleep(wait)
    raise RuntimeError(f"{max_retries + 1} denemede başarısız: {url}") from last_exc


def _retry_after(value: str | None, attempt: int) -> float:
    """Retry-After saniye değilse (örn. HTTP tarihi) üstel beklemeye düşer."""
    try:
        return float(value) if value else 2.0**attempt
    except ValueError:
        return 2.0**attempt
