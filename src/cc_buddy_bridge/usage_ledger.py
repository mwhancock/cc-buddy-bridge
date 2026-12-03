"""Token / USD totals for usage that doesn't come from Claude Code transcripts.

The JSONL tailer recomputes Claude Code's totals from transcripts on disk, so
they survive a restart. Proxied OpenRouter traffic leaves no transcript, so its
totals are persisted here. Never raises on IO.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger(__name__)

_FIELDS = ("prompt_tokens", "completion_tokens", "cost")


def default_path() -> Path:
    """Next to the audit log (see audit.default_path)."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path.home() / "AppData" / "Local"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "cc-buddy-bridge" / "openrouter_usage.json"


def _today_key() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d")


def _zero() -> dict[str, float]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}


def _load_totals(raw: object) -> dict[str, float]:
    out = _zero()
    if isinstance(raw, dict):
        for key in _FIELDS:
            v = raw.get(key)
            if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0:
                out[key] = v
    return out


class UsageLedger:
    """``path=None`` keeps everything in memory."""

    def __init__(self, path: Optional[Path] = None, today: Callable[[], str] = _today_key) -> None:
        self.path = path
        self._today_fn = today
        self._day = today()
        self._cumulative = _zero()
        self._today = _zero()
        self._write_failed = False
        self._load()

    def record(self, prompt_tokens: int, completion_tokens: int, cost: float) -> None:
        self._roll()
        for bucket in (self._cumulative, self._today):
            bucket["prompt_tokens"] += prompt_tokens
            bucket["completion_tokens"] += completion_tokens
            bucket["cost"] += cost
        self._save()

    @property
    def cumulative(self) -> dict[str, float]:
        return dict(self._cumulative)

    @property
    def today(self) -> dict[str, float]:
        self._roll()
        return dict(self._today)

    def _roll(self) -> None:
        day = self._today_fn()
        if day != self._day:
            self._day = day
            self._today = _zero()

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            with self.path.open(encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            log.warning("usage ledger: could not read %s (%s); starting from zero", self.path, e)
            return
        if not isinstance(data, dict):
            return
        self._cumulative = _load_totals(data.get("cumulative"))
        if data.get("day") == self._day:
            self._today = _load_totals(data.get("today"))

    def _save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("w", encoding="utf-8") as f:
                json.dump({"day": self._day, "today": self._today, "cumulative": self._cumulative}, f)
            os.replace(tmp, self.path)
        except OSError as e:
            if not self._write_failed:
                log.warning("usage ledger: write to %s failed: %s", self.path, e)
                self._write_failed = True
