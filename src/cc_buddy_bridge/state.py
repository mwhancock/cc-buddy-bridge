"""In-memory aggregated state across all live Claude Code sessions, plus
external API traffic (the OpenRouter proxy)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from .fx import FALLBACK_USD_CAD
from .usage_ledger import UsageLedger


@dataclass
class PendingPermission:
    """A tool call waiting on a stick-button decision."""
    tool_use_id: str
    tool_name: str
    hint: str
    session_id: str
    issued_at: float  # monotonic seconds


@dataclass
class Session:
    session_id: str
    started_at: float
    transcript_path: Optional[str] = None
    cwd: Optional[str] = None
    running: bool = False
    pending: Optional[PendingPermission] = None


@dataclass
class Entry:
    """One transcript-style line surfaced on the stick."""
    at: float  # wall-clock epoch seconds (for formatting HH:MM)
    text: str


class State:
    """Aggregator. Hook handlers mutate this via the public methods below."""

    MAX_ENTRIES = 8  # stick's display can only hold a few

    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}
        self.entries: list[Entry] = []
        # Claude Code's totals (from transcripts). The public tokens_* / cost_*
        # properties add external_usage on top.
        self._cc_tokens_cumulative: int = 0
        self._cc_tokens_today: int = 0
        self.tokens_day_key: str = _today_key()
        # USD cost estimates derived from the same usage records that feed
        # tokens_*. See pricing.py. Displayed in the statusline.
        self._cc_cost_cumulative: float = 0.0
        self._cc_cost_today: float = 0.0
        # Usage with no transcript (OpenRouter proxy). In-memory here; the
        # daemon swaps in a persisted ledger.
        self.external_usage = UsageLedger()
        # Ids of in-flight external completions.
        self.external_inflight: set[str] = set()
        # USD→CAD rate applied when reporting cost (see fx.py). Refreshed
        # daily by the daemon; starts at the built-in fallback.
        self.usd_to_cad: float = FALLBACK_USD_CAD
        # Monotonic timestamp until which heartbeats should carry
        # ``completed: true`` — the firmware's celebrate-animation trigger.
        # Pulsed by turn_end, observed by build_heartbeat.
        self.completed_until: float = 0.0
        # Telemetry for the stick: model + billing backend, tracked separately
        # for Claude Code and external traffic. The more recent one is shown.
        self._cc_model: tuple[str, str, float] = ("", "", 0.0)  # model, provider, epoch
        self._ext_model: tuple[str, str, float] = ("", "", 0.0)
        # Claude subscription allowance (see allowance.py). -1 = unknown.
        self._allowance: tuple[int, int, int, int] = (-1, -1, -1, -1)

    # ---- session lifecycle ----

    def session_start(self, session_id: str, transcript_path: str | None = None, cwd: str | None = None) -> None:
        if session_id not in self.sessions:
            self.sessions[session_id] = Session(
                session_id=session_id,
                started_at=time.time(),
                transcript_path=transcript_path,
                cwd=cwd,
            )

    def session_end(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    # ---- turn lifecycle ----

    def turn_begin(self, session_id: str) -> None:
        s = self.sessions.get(session_id)
        if s is not None:
            s.running = True

    def turn_end(self, session_id: str) -> None:
        s = self.sessions.get(session_id)
        if s is not None:
            s.running = False

    # ---- external (proxied) completions ----

    def external_begin(self, request_id: str) -> None:
        self.external_inflight.add(request_id)

    def external_end(self, request_id: str) -> None:
        self.external_inflight.discard(request_id)

    # ---- permission lifecycle ----

    def permission_pending(
        self,
        session_id: str,
        tool_use_id: str,
        tool_name: str,
        hint: str,
    ) -> PendingPermission:
        p = PendingPermission(
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            hint=hint,
            session_id=session_id,
            issued_at=time.monotonic(),
        )
        s = self.sessions.get(session_id)
        if s is None:
            s = Session(session_id=session_id, started_at=time.time())
            self.sessions[session_id] = s
        s.pending = p
        return p

    def permission_resolved(self, tool_use_id: str) -> Optional[PendingPermission]:
        """Clear the pending permission with this tool_use_id across any session. Returns it."""
        for s in self.sessions.values():
            if s.pending is not None and s.pending.tool_use_id == tool_use_id:
                p = s.pending
                s.pending = None
                return p
        return None

    def find_pending_by_id(self, tool_use_id: str) -> Optional[PendingPermission]:
        for s in self.sessions.values():
            if s.pending is not None and s.pending.tool_use_id == tool_use_id:
                return s.pending
        return None

    def first_pending(self) -> Optional[PendingPermission]:
        """Oldest pending permission across sessions (for stick's single-prompt display)."""
        pendings = [s.pending for s in self.sessions.values() if s.pending is not None]
        if not pendings:
            return None
        return min(pendings, key=lambda p: p.issued_at)

    # ---- celebrate pulse ----

    def pulse_completed(self, duration_secs: float = 5.0) -> None:
        """Make subsequent heartbeats include ``completed: true`` for a few
        seconds — firmware reads that field as the celebrate-animation
        trigger (data.h:_applyJson → main.cpp:derive)."""
        self.completed_until = time.monotonic() + duration_secs

    @property
    def is_celebrating(self) -> bool:
        return time.monotonic() < self.completed_until

    # ---- entries ----

    def add_entry(self, text: str, at: Optional[float] = None) -> None:
        text = text.strip()
        if not text:
            return
        self.entries.insert(0, Entry(at=at if at is not None else time.time(), text=text))
        del self.entries[self.MAX_ENTRIES:]

    # ---- tokens ----

    def set_tokens(
        self,
        cumulative: int,
        today: int,
        cost_cumulative: float = 0.0,
        cost_today: float = 0.0,
    ) -> None:
        """Called by the JSONL tailer after recomputing from transcript files."""
        day = _today_key()
        if day != self.tokens_day_key:
            self.tokens_day_key = day
        self._cc_tokens_cumulative = cumulative
        self._cc_tokens_today = today
        self._cc_cost_cumulative = cost_cumulative
        self._cc_cost_today = cost_today

    # "Tokens" means output tokens throughout, matching the transcript totals;
    # prompt tokens show up in cost.

    @property
    def tokens_cumulative(self) -> int:
        return self._cc_tokens_cumulative + int(self.external_usage.cumulative["completion_tokens"])

    @property
    def tokens_today(self) -> int:
        return self._cc_tokens_today + int(self.external_usage.today["completion_tokens"])

    @property
    def cost_cumulative(self) -> float:
        return self._cc_cost_cumulative + self.external_usage.cumulative["cost"]

    @property
    def cost_today(self) -> float:
        return self._cc_cost_today + self.external_usage.today["cost"]

    # ---- telemetry ----

    @property
    def cost_cumulative_cad(self) -> float:
        return self.cost_cumulative * self.usd_to_cad

    @property
    def cost_today_cad(self) -> float:
        return self.cost_today * self.usd_to_cad

    def set_model(self, model: str, provider: str, at: float = 0.0) -> None:
        """Claude Code's model. ``at`` is the transcript record's timestamp."""
        self._cc_model = (model, provider, at)

    def set_external_model(self, model: str, provider: str, at: float) -> None:
        self._ext_model = (model, provider, at)

    @property
    def _active_model(self) -> tuple[str, str, float]:
        if self._ext_model[0] and self._ext_model[2] >= self._cc_model[2]:
            return self._ext_model
        return self._cc_model

    @property
    def model(self) -> str:
        return self._active_model[0]

    @property
    def provider(self) -> str:
        return self._active_model[1]

    def set_allowance(self, five_hour_pct: int, seven_day_pct: int,
                      five_hour_reset: int, seven_day_reset: int) -> None:
        self._allowance = (five_hour_pct, seven_day_pct, five_hour_reset, seven_day_reset)

    def _allowance_field(self, index: int) -> int:
        # The allowance is the Claude subscription's; it says nothing about
        # OpenRouter, so report unknown while that's the active provider.
        return -1 if self.provider == "openrouter" else self._allowance[index]

    @property
    def allow_5h_pct(self) -> int:
        return self._allowance_field(0)

    @property
    def allow_7d_pct(self) -> int:
        return self._allowance_field(1)

    @property
    def allow_5h_reset(self) -> int:
        return self._allowance_field(2)

    @property
    def allow_7d_reset(self) -> int:
        return self._allowance_field(3)

    # ---- aggregates ----

    @property
    def total(self) -> int:
        # Each in-flight external completion counts as a running session.
        return len(self.sessions) + len(self.external_inflight)

    @property
    def running_count(self) -> int:
        return sum(1 for s in self.sessions.values() if s.running) + len(self.external_inflight)

    @property
    def waiting_count(self) -> int:
        return sum(1 for s in self.sessions.values() if s.pending is not None)


def _today_key() -> str:
    return datetime.now(tz=timezone.utc).astimezone().strftime("%Y-%m-%d")
