"""Claude subscription allowance (5-hour / 7-day usage windows).

Reads the Claude Code OAuth access token that the CLI already stores locally
and queries ``GET https://api.anthropic.com/api/oauth/usage`` for the
utilization of the rolling 5-hour and 7-day windows.

Design constraints:

- **Read-only on credentials.** We never refresh the token ourselves: an OAuth
  refresh rotates the refresh token, which would silently log Claude Code out.
  If the access token has expired we report "unknown" and pick up the fresh
  one Claude Code writes the next time it runs.
- **Rate-limited.** At most one request per ``MIN_POLL_SECS``; the daemon
  polls every ``DEFAULT_POLL_SECS`` (override with ``CC_BUDDY_ALLOWANCE_POLL_SECS``,
  clamped to 3-5 minutes).
- **Never raises.** Every failure (no token, expired token, network error,
  HTTP error, unexpected JSON) yields ``Allowance.unknown()``, whose
  percentages are ``-1`` on the wire.
- ``CC_BUDDY_BRIDGE_NO_ALLOWANCE=1`` disables the feature entirely (no
  credential read, no network).

Token sources, in order:

1. ``$CLAUDE_CONFIG_DIR/.credentials.json`` or ``~/.claude/.credentials.json``
   (where Claude Code stores it on Linux).
2. The Secret Service keyring (GNOME Keyring / KWallet) via the optional
   ``secretstorage`` package, falling back to libsecret's ``secret-tool`` CLI.
   Looks up items with ``service = "Claude Code-credentials"``. Locked
   collections are skipped — we never trigger an unlock prompt from a daemon.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from . import __version__

log = logging.getLogger(__name__)

USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
OAUTH_BETA_HEADER = "oauth-2025-04-20"
USER_AGENT = f"cc-buddy-bridge/{__version__}"
HTTP_TIMEOUT_SECS = 5.0

MIN_POLL_SECS = 180.0
MAX_POLL_SECS = 300.0
DEFAULT_POLL_SECS = 240.0

KEYRING_SERVICE = "Claude Code-credentials"

# Treat a token as expired slightly early so we don't fire a request that
# will 401 mid-flight.
_EXPIRY_SKEW_SECS = 30.0


def disabled() -> bool:
    return os.environ.get("CC_BUDDY_BRIDGE_NO_ALLOWANCE") == "1"


def poll_interval() -> float:
    raw = os.environ.get("CC_BUDDY_ALLOWANCE_POLL_SECS", "").strip()
    if not raw:
        return DEFAULT_POLL_SECS
    try:
        val = float(raw)
    except ValueError:
        return DEFAULT_POLL_SECS
    if not math.isfinite(val):
        return DEFAULT_POLL_SECS
    return min(max(val, MIN_POLL_SECS), MAX_POLL_SECS)


@dataclass(frozen=True)
class Allowance:
    """One snapshot. Percentages are 0-100 ints, or -1 when unknown.
    Reset times are unix epoch seconds, or -1 when unknown."""

    five_hour_pct: int
    seven_day_pct: int
    five_hour_reset: int
    seven_day_reset: int
    fetched_at: float  # wall clock; 0 when never fetched

    @classmethod
    def unknown(cls) -> "Allowance":
        return cls(-1, -1, -1, -1, 0.0)

    @property
    def ok(self) -> bool:
        return self.five_hour_pct >= 0 or self.seven_day_pct >= 0


# ---- credentials ----

def _credentials_paths() -> list[Path]:
    paths: list[Path] = []
    cfg = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if cfg:
        paths.append(Path(cfg).expanduser() / ".credentials.json")
    paths.append(Path.home() / ".claude" / ".credentials.json")
    return paths


def _token_from_blob(blob: Any, now: float) -> Optional[str]:
    """Extract a non-expired access token from the credentials JSON shape
    ``{"claudeAiOauth": {"accessToken": ..., "expiresAt": <ms epoch>}}``."""
    if not isinstance(blob, dict):
        return None
    oauth = blob.get("claudeAiOauth")
    if not isinstance(oauth, dict):
        return None
    token = oauth.get("accessToken")
    if not isinstance(token, str) or not token:
        return None
    expires_at = oauth.get("expiresAt")
    if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool):
        # Claude Code writes milliseconds; tolerate seconds just in case.
        exp_secs = expires_at / 1000.0 if expires_at > 1e11 else float(expires_at)
        if exp_secs - _EXPIRY_SKEW_SECS <= now:
            log.debug("allowance: OAuth access token expired at %s", exp_secs)
            return None
    return token


def _token_from_file(now: float) -> tuple[Optional[str], bool]:
    """Returns (token, found_file). ``found_file`` lets the caller skip the
    keyring when a credentials file exists but its token is expired."""
    for path in _credentials_paths():
        try:
            with path.open(encoding="utf-8") as f:
                blob = json.load(f)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as e:
            log.debug("allowance: could not read %s: %s", path, e)
            continue
        return _token_from_blob(blob, now), True
    return None, False


def _token_from_secretstorage(now: float) -> Optional[str]:
    try:
        import secretstorage  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        conn = secretstorage.dbus_init()
    except Exception as e:  # noqa: BLE001
        log.debug("allowance: secretstorage unavailable: %s", e)
        return None
    try:
        for collection in secretstorage.get_all_collections(conn):
            if collection.is_locked():
                continue
            for item in collection.search_items({"service": KEYRING_SERVICE}):
                try:
                    blob = json.loads(item.get_secret().decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    continue
                token = _token_from_blob(blob, now)
                if token:
                    return token
    except Exception as e:  # noqa: BLE001
        log.debug("allowance: secretstorage lookup failed: %s", e)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    return None


def _token_from_secret_tool(now: float) -> Optional[str]:
    exe = shutil.which("secret-tool")
    if exe is None:
        return None
    try:
        proc = subprocess.run(
            [exe, "lookup", "service", KEYRING_SERVICE],
            capture_output=True, timeout=5.0, check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("allowance: secret-tool failed: %s", e)
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        blob = json.loads(proc.stdout.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return _token_from_blob(blob, now)


def read_access_token(now: Optional[float] = None) -> Optional[str]:
    """Best-effort lookup of a valid Claude Code OAuth access token."""
    now = time.time() if now is None else now
    token, found_file = _token_from_file(now)
    if token or found_file:
        return token
    return _token_from_secretstorage(now) or _token_from_secret_tool(now)


# ---- usage endpoint ----

def _fetch_usage(token: str) -> Optional[dict[str, Any]]:
    req = urllib.request.Request(USAGE_URL, headers={
        "Authorization": f"Bearer {token}",
        "anthropic-beta": OAUTH_BETA_HEADER,
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    })
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECS) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        log.info("allowance: usage endpoint returned HTTP %s", e.code)
        return None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        log.debug("allowance: usage fetch failed: %s", e)
        return None
    return payload if isinstance(payload, dict) else None


def _parse_window(win: Any) -> tuple[int, int]:
    """(pct, reset_epoch) for one window object. A ``null`` window means no
    usage has started a window yet, i.e. 0%. Anything malformed is -1."""
    if win is None:
        return 0, -1
    if not isinstance(win, dict):
        return -1, -1
    # Prefer the unrounded value when the API provides it.
    util = win.get("utilization_precise")
    if not isinstance(util, (int, float)) or isinstance(util, bool):
        util = win.get("utilization")
    if isinstance(util, (int, float)) and not isinstance(util, bool) and math.isfinite(util):
        pct = int(round(min(max(float(util), 0.0), 100.0)))
    elif util is None:
        pct = 0
    else:
        pct = -1
    return pct, _parse_reset(win.get("resets_at"))


def _parse_reset(raw: Any) -> int:
    if not isinstance(raw, str) or not raw:
        return -1
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return -1
    if dt.tzinfo is None:
        return -1
    return int(dt.timestamp())


def parse_usage(payload: dict[str, Any], now: Optional[float] = None) -> Allowance:
    if "five_hour" not in payload and "seven_day" not in payload:
        return Allowance.unknown()
    fh_pct, fh_reset = _parse_window(payload.get("five_hour"))
    sd_pct, sd_reset = _parse_window(payload.get("seven_day"))
    return Allowance(
        five_hour_pct=fh_pct,
        seven_day_pct=sd_pct,
        five_hour_reset=fh_reset,
        seven_day_reset=sd_reset,
        fetched_at=time.time() if now is None else now,
    )


class AllowancePoller:
    """Rate-limited, cached fetcher. ``get()`` is blocking (urllib); call it
    via ``asyncio.to_thread``. Never raises."""

    def __init__(self, min_interval: float = MIN_POLL_SECS) -> None:
        self.min_interval = min_interval
        self._cached: Allowance = Allowance.unknown()
        self._last_attempt: Optional[float] = None  # monotonic

    @property
    def cached(self) -> Allowance:
        return self._cached

    def get(self) -> Allowance:
        now = time.monotonic()
        if self._last_attempt is not None and (now - self._last_attempt) < self.min_interval:
            return self._cached
        self._last_attempt = now
        try:
            self._cached = self._fetch()
        except Exception:  # noqa: BLE001 — belt and braces; must never crash the daemon
            log.exception("allowance: unexpected error")
            self._cached = Allowance.unknown()
        return self._cached

    def _fetch(self) -> Allowance:
        if disabled():
            return Allowance.unknown()
        token = read_access_token()
        if token is None:
            log.debug("allowance: no valid OAuth token; reporting unknown")
            return Allowance.unknown()
        payload = _fetch_usage(token)
        if payload is None:
            return Allowance.unknown()
        return parse_usage(payload)
