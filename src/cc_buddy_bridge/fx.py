"""USD → CAD exchange rate for cost estimates.

Model prices (pricing.py) are published in USD; the bridge reports spend in
CAD. The rate comes from the Bank of Canada's Valet API (free, no key), the
official daily average published each business day:

    GET https://www.bankofcanada.ca/valet/observations/FXUSDCAD/json?recent=1
    → {"observations": [{"d": "2026-12-02", "FXUSDCAD": {"v": "1.4012"}}], ...}

Resolution order:

1. ``CC_BUDDY_USD_CAD_RATE`` env var — a fixed rate; disables the fetch.
2. On-disk cache, if fetched within ``CACHE_TTL_SECS``.
3. Fresh fetch from the Bank of Canada (cached on success).
4. A stale cache entry, if the fetch failed.
5. ``FALLBACK_USD_CAD``.

Never raises; every failure falls through to the next source.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

from . import __version__
from .version_check import _cache_path as _update_cache_path

log = logging.getLogger(__name__)

BOC_URL = "https://www.bankofcanada.ca/valet/observations/FXUSDCAD/json?recent=1"
USER_AGENT = f"cc-buddy-bridge/{__version__}"
HTTP_TIMEOUT_SECS = 5.0
CACHE_TTL_SECS = 24 * 3600

# Bank of Canada daily average for 2026-12-02. Only used when there is no env
# override, no cache, and the fetch fails.
FALLBACK_USD_CAD = 1.4235

# Reject anything outside this band as garbage (a parse bug, an inverted
# CADUSD quote, ...). USD/CAD has stayed within ~0.9-1.6 for decades.
_SANE_MIN, _SANE_MAX = 0.5, 3.0


@dataclass(frozen=True)
class Rate:
    usd_to_cad: float
    source: str        # "env" | "cache" | "boc" | "stale-cache" | "fallback"
    as_of: str = ""    # BoC observation date (YYYY-MM-DD) when known


def _sane(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or not (_SANE_MIN <= f <= _SANE_MAX):
        return None
    return f


def _cache_file():
    return _update_cache_path().parent / "fx_usdcad.json"


def _load_cache() -> Optional[tuple[float, str, float]]:
    """(rate, as_of, fetched_at) or None."""
    try:
        with _cache_file().open(encoding="utf-8") as f:
            data = json.load(f)
        rate = _sane(data["rate"])
        fetched_at = float(data["fetched_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if rate is None:
        return None
    return rate, str(data.get("as_of") or ""), fetched_at


def _save_cache(rate: float, as_of: str) -> None:
    path = _cache_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump({"rate": rate, "as_of": as_of, "fetched_at": time.time()}, f)
    except OSError as e:
        log.debug("fx: cache write failed: %s", e)


def parse_boc(payload: Any) -> Optional[tuple[float, str]]:
    """Extract (rate, date) from a Valet observations payload."""
    if not isinstance(payload, dict):
        return None
    obs = payload.get("observations")
    if not isinstance(obs, list) or not obs:
        return None
    # recent=1 gives one row, but take the newest defensively.
    rows = [o for o in obs if isinstance(o, dict)]
    rows.sort(key=lambda o: str(o.get("d") or ""))
    for row in reversed(rows):
        series = row.get("FXUSDCAD")
        if isinstance(series, dict):
            rate = _sane(series.get("v"))
            if rate is not None:
                return rate, str(row.get("d") or "")
    return None


def _fetch() -> Optional[tuple[float, str]]:
    req = urllib.request.Request(BOC_URL, headers={
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECS) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        log.info("fx: Bank of Canada returned HTTP %s", e.code)
        return None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        log.debug("fx: Bank of Canada fetch failed: %s", e)
        return None
    return parse_boc(payload)


def usd_to_cad() -> Rate:
    """Current USD→CAD rate. Blocking (may do one HTTP call); run on a thread."""
    raw = os.environ.get("CC_BUDDY_USD_CAD_RATE", "").strip()
    if raw:
        rate = _sane(raw)
        if rate is not None:
            return Rate(rate, "env")
        log.warning("fx: ignoring invalid CC_BUDDY_USD_CAD_RATE=%r", raw)

    cached = _load_cache()
    if cached is not None and (time.time() - cached[2]) < CACHE_TTL_SECS:
        return Rate(cached[0], "cache", cached[1])

    try:
        fetched = _fetch()
    except Exception:  # noqa: BLE001 — must never crash the daemon
        log.exception("fx: unexpected error")
        fetched = None
    if fetched is not None:
        _save_cache(*fetched)
        return Rate(fetched[0], "boc", fetched[1])

    if cached is not None:
        return Rate(cached[0], "stale-cache", cached[1])
    return Rate(FALLBACK_USD_CAD, "fallback")
