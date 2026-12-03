"""OpenRouter response parsing, pricing fallback, and state tracking.

No network or HTTP server code here (that's openrouter_proxy.py), so all of it
is testable without aiohttp.

Handles the Chat Completions / Completions response shapes:

- Non-streaming: one JSON object with ``model`` and ``usage``.
- Streaming: SSE ``data:`` events, ``: OPENROUTER PROCESSING`` keepalive
  comments, a late chunk carrying ``usage``, then ``data: [DONE]``. Mid-stream
  failures arrive as a chunk with a top-level ``error`` object.

``usage.cost`` is in USD and OpenRouter always includes it, so requests are
forwarded unmodified.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .state import State

log = logging.getLogger(__name__)

PROVIDER = "openrouter"

# Parsing is a side channel: past this much buffered data we stop parsing
# rather than grow without bound. Forwarding to the client is unaffected.
MAX_BUFFER_BYTES = 32 * 1024 * 1024


@dataclass
class CompletionUsage:
    """What one completion consumed. ``cost`` is None when OpenRouter didn't
    report it (the caller then falls back to the model's list price)."""

    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    cost: Optional[float] = None
    has_usage: bool = False


def _count(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return 0
    return max(int(v), 0)


def _amount(v: Any) -> Optional[float]:
    """Non-negative finite number (or numeric string), else None."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f >= 0 else None


class ResponseParser:
    """Incremental parser for one response body. Feed it the bytes exactly as
    they arrive (chunk boundaries may fall anywhere), then call ``close()``."""

    def __init__(self, streaming: bool) -> None:
        self.streaming = streaming
        self.usage = CompletionUsage()
        self.error: Optional[str] = None
        self._buf = bytearray()
        self._data_lines: list[bytes] = []
        self._overflow = False

    def feed(self, chunk: bytes) -> None:
        if self._overflow:
            return
        self._buf.extend(chunk)
        if self.streaming:
            while (nl := self._buf.find(b"\n")) >= 0:
                line = bytes(self._buf[:nl]).rstrip(b"\r")
                del self._buf[: nl + 1]
                self._line(line)
        if len(self._buf) > MAX_BUFFER_BYTES:
            log.warning("openrouter: response too large to parse; usage not tracked")
            self._overflow = True
            self._buf.clear()

    def close(self) -> CompletionUsage:
        if self.streaming:
            # A stream cut short may lack the trailing newline / blank line.
            if self._buf:
                self._line(bytes(self._buf).rstrip(b"\r"))
            self._dispatch()
        elif self._buf:
            self._json(bytes(self._buf))
        self._buf.clear()
        return self.usage

    def _line(self, line: bytes) -> None:
        if not line:
            self._dispatch()  # blank line ends an SSE event
        elif line.startswith(b"data:"):
            self._data_lines.append(line[5:].removeprefix(b" "))
        # Comments (":...") and other SSE fields carry nothing we need.

    def _dispatch(self) -> None:
        if not self._data_lines:
            return
        data = b"\n".join(self._data_lines)
        self._data_lines = []
        if data.strip() != b"[DONE]":
            self._json(data)

    def _json(self, data: bytes) -> None:
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError, RecursionError):
            return
        if not isinstance(obj, dict):
            return
        model = obj.get("model")
        if isinstance(model, str) and model:
            self.usage.model = model
        err = obj.get("error")
        if isinstance(err, dict):
            self.error = f"{err.get('code')}: {err.get('message')}"
        usage = obj.get("usage")
        if isinstance(usage, dict):
            self._usage(usage)

    def _usage(self, usage: dict[str, Any]) -> None:
        u = self.usage
        details = usage.get("prompt_tokens_details")
        details = details if isinstance(details, dict) else {}
        u.has_usage = True
        u.prompt_tokens = _count(usage.get("prompt_tokens"))
        u.completion_tokens = _count(usage.get("completion_tokens"))
        u.cached_tokens = _count(details.get("cached_tokens"))
        u.cache_write_tokens = _count(details.get("cache_write_tokens"))
        u.cost = _amount(usage.get("cost"))


def request_model(body: bytes) -> str:
    """The model a completion request asks for, or "" if it doesn't say."""
    try:
        model = json.loads(body).get("model")
    except (ValueError, AttributeError, RecursionError):
        return ""
    return model if isinstance(model, str) else ""


# ---- pricing fallback ----

def parse_model_pricing(payload: Any) -> dict[str, dict[str, Any]]:
    """Index a ``GET /api/v1/models`` payload by model id (and canonical slug,
    since responses sometimes name the dated version)."""
    out: dict[str, dict[str, Any]] = {}
    data = payload.get("data") if isinstance(payload, dict) else None
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("pricing"), dict):
            continue
        slug, model_id = item.get("canonical_slug"), item.get("id")
        if isinstance(slug, str) and slug:
            out.setdefault(slug, item["pricing"])
        if isinstance(model_id, str) and model_id:
            out[model_id] = item["pricing"]  # an exact id beats a shared slug
    return out


def cost_from_pricing(usage: CompletionUsage, pricing: Optional[dict[str, Any]]) -> Optional[float]:
    """USD from list prices (strings, USD per token). None if unpriceable —
    including the "-1" OpenRouter uses for dynamic routers."""
    if not pricing:
        return None
    prompt_rate = _amount(pricing.get("prompt"))
    completion_rate = _amount(pricing.get("completion"))
    if prompt_rate is None or completion_rate is None:
        return None
    read_rate = _amount(pricing.get("input_cache_read"))
    write_rate = _amount(pricing.get("input_cache_write"))
    cached = min(usage.cached_tokens, usage.prompt_tokens)
    written = min(usage.cache_write_tokens, usage.prompt_tokens - cached)
    return (
        (usage.prompt_tokens - cached - written) * prompt_rate
        + cached * (prompt_rate if read_rate is None else read_rate)
        + written * (prompt_rate if write_rate is None else write_rate)
        + usage.completion_tokens * completion_rate
        + (_amount(pricing.get("request")) or 0.0)
    )


# ---- state tracking ----

class OpenRouterTracker:
    """Applies proxy events to the daemon's State. ``on_change`` is called after
    each mutation so the daemon can push a heartbeat; it must not block."""

    def __init__(self, state: State, on_change: Callable[[], None],
                 clock: Callable[[], float] = time.time) -> None:
        self.state = state
        self.on_change = on_change
        self.clock = clock

    def request_started(self, request_id: str, model: str = "") -> None:
        self.state.external_begin(request_id)
        # Show OpenRouter while busy; the response may name a more exact id.
        if model:
            self.state.set_external_model(model, PROVIDER, at=self.clock())
        self.on_change()

    def model_seen(self, model: str) -> None:
        self.state.set_external_model(model, PROVIDER, at=self.clock())
        self.on_change()

    def request_finished(self, request_id: str) -> None:
        self.state.external_end(request_id)
        self.on_change()

    def usage_recorded(self, usage: CompletionUsage, cost_usd: float) -> None:
        self.state.external_usage.record(usage.prompt_tokens, usage.completion_tokens, cost_usd)
        if usage.model:
            self.state.set_external_model(usage.model, PROVIDER, at=self.clock())
        log.info("openrouter: model=%s prompt=%d completion=%d cost=$%.6f",
                 usage.model or "?", usage.prompt_tokens, usage.completion_tokens, cost_usd)
        self.on_change()
