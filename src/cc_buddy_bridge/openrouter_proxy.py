"""Local pass-through proxy for the OpenRouter API.

Clients point their base URL at ``http://127.0.0.1:11435/v1`` and keep using
their own API key: headers are forwarded, never stored or logged, and the proxy
adds no credentials of its own. Bodies are relayed as they arrive; a copy of
completion responses is parsed for model / usage (see openrouter.py).

Needs aiohttp (``pip install -e '.[openrouter]'``). The daemon imports this
module only when the proxy is enabled.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Optional

import aiohttp
from aiohttp import web
from multidict import CIMultiDict
from yarl import URL

from .openrouter import (
    CompletionUsage,
    OpenRouterTracker,
    ResponseParser,
    cost_from_pricing,
    parse_model_pricing,
    request_model,
)

log = logging.getLogger(__name__)

DEFAULT_UPSTREAM = "https://openrouter.ai/api/v1"
# Loopback only, deliberately not configurable: anyone who can reach the proxy
# can influence the stats on the stick.
HOST = "127.0.0.1"

# POST paths (relative to the API root) whose responses we track. Everything
# else is relayed untouched.
TRACKED_PATHS = {"chat/completions", "completions"}

MAX_REQUEST_BYTES = 100 * 1024 * 1024  # base64 images make big requests
PRICING_TTL_SECS = 24 * 3600
PRICING_RETRY_SECS = 300

_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "content-length",
}
# content-encoding: aiohttp has already decompressed the body in both
# directions, so the header would no longer describe it.
_DROP_REQUEST = _HOP_BY_HOP | {"host", "accept-encoding", "content-encoding", "expect"}
_DROP_RESPONSE = _HOP_BY_HOP | {"content-encoding"}


def _forward_headers(headers: Any, drop: set[str]) -> CIMultiDict:
    return CIMultiDict((k, v) for k, v in headers.items() if k.lower() not in drop)


def api_path(raw_path: str) -> str:
    """Path relative to the API root. Accepts ``/api/v1/x``, ``/v1/x`` and ``/x``."""
    path = raw_path.lstrip("/")
    for prefix in ("api/v1", "v1"):
        if path == prefix or path.startswith(prefix + "/"):
            return path[len(prefix):].lstrip("/")
    return path


class OpenRouterProxy:
    def __init__(self, tracker: OpenRouterTracker, port: int,
                 upstream: str = DEFAULT_UPSTREAM) -> None:
        self.tracker = tracker
        self.port = port
        self.upstream = upstream.rstrip("/")
        self._session: Optional[aiohttp.ClientSession] = None
        self._runner: Optional[web.AppRunner] = None
        self._pricing: dict[str, dict[str, Any]] = {}
        self._pricing_next_fetch = 0.0
        self._pricing_lock = asyncio.Lock()
        self._pricing_tasks: set[asyncio.Task] = set()

    async def start(self) -> None:
        """Raises OSError if the port can't be bound."""
        self._session = aiohttp.ClientSession(
            trust_env=True,  # honour HTTPS_PROXY
            cookie_jar=aiohttp.DummyCookieJar(),  # never share cookies between clients
            # No total timeout: long completions are normal.
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=600),
        )
        app = web.Application(client_max_size=MAX_REQUEST_BYTES)
        app.router.add_route("*", "/{tail:.*}", self._handle)
        # handler_cancellation: a client hanging up must cancel the upstream
        # request, or the buddy would stay busy until it finished.
        self._runner = web.AppRunner(app, access_log=None, handler_cancellation=True,
                                     shutdown_timeout=2.0)
        try:
            await self._runner.setup()
            await web.TCPSite(self._runner, HOST, self.port).start()
        except BaseException:
            await self.stop()
            raise
        self.port = self._runner.addresses[0][1]  # resolves port 0
        log.info("openrouter proxy: http://%s:%d/v1 → %s", HOST, self.port, self.upstream)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        for task in list(self._pricing_tasks):
            task.cancel()
        await asyncio.gather(*self._pricing_tasks, return_exceptions=True)
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        assert self._session is not None
        path = api_path(request.rel_url.raw_path)
        if ".." in path.split("/"):
            return _error(400, "invalid path")
        url = f"{self.upstream}/{path}" if path else self.upstream
        if request.rel_url.raw_query_string:
            url += "?" + request.rel_url.raw_query_string
        tracked = request.method == "POST" and path.rstrip("/") in TRACKED_PATHS
        body = await request.read()
        headers = _forward_headers(request.headers, _DROP_REQUEST)
        headers["Accept-Encoding"] = "identity"

        request_id = uuid.uuid4().hex
        parser: Optional[ResponseParser] = None
        response: Optional[web.StreamResponse] = None
        if tracked:
            self.tracker.request_started(request_id, request_model(body))
        try:
            async with self._session.request(
                request.method, URL(url, encoded=True), headers=headers,
                data=body or None, allow_redirects=False,
            ) as upstream:
                response = web.StreamResponse(
                    status=upstream.status, reason=upstream.reason,
                    headers=_forward_headers(upstream.headers, _DROP_RESPONSE),
                )
                if tracked and 200 <= upstream.status < 300:
                    parser = ResponseParser(streaming=upstream.content_type == "text/event-stream")
                await response.prepare(request)
                model = ""
                async for chunk in upstream.content.iter_any():
                    # Parse before writing, so usage survives a client that
                    # hangs up right after receiving it.
                    if parser is not None:
                        parser.feed(chunk)
                        if parser.usage.model != model:
                            model = parser.usage.model
                            self.tracker.model_seen(model)
                    await response.write(chunk)
                await response.write_eof()
                return response
        except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionResetError) as e:
            # Once a response exists, a bare reset comes from writing to our
            # client; before that it can only be the upstream connection.
            if response is not None and isinstance(e, ConnectionResetError):
                log.debug("openrouter proxy: client disconnected")
                return response
            log.warning("openrouter proxy: upstream request failed: %s", type(e).__name__)
            if response is None or not response.prepared:
                return _error(502, f"upstream request failed: {type(e).__name__}")
            # Mid-stream: drop the connection so the client sees a truncated
            # response instead of a cleanly finished one.
            if request.transport is not None:
                request.transport.close()
            return response
        finally:
            if tracked:
                self.tracker.request_finished(request_id)
                if parser is not None:
                    self._account(parser)

    def _account(self, parser: ResponseParser) -> None:
        usage = parser.close()
        if parser.error:
            log.warning("openrouter: completion error: %s", parser.error[:200])
        if not usage.has_usage:
            log.info("openrouter: no usage in response (model=%s); not counted", usage.model or "?")
        elif usage.cost is not None:
            self.tracker.usage_recorded(usage, usage.cost)
        else:
            # Needs a price lookup; don't hold up the client's response for it.
            task = asyncio.create_task(self._account_from_pricing(usage))
            self._pricing_tasks.add(task)
            task.add_done_callback(self._pricing_tasks.discard)

    async def _account_from_pricing(self, usage: CompletionUsage) -> None:
        cost = cost_from_pricing(usage, (await self._load_pricing()).get(usage.model))
        if cost is None:
            log.warning("openrouter: no cost or list price for model=%s; counting tokens at $0",
                        usage.model or "?")
        self.tracker.usage_recorded(usage, cost or 0.0)

    async def _load_pricing(self) -> dict[str, dict[str, Any]]:
        assert self._session is not None
        async with self._pricing_lock:
            if time.monotonic() < self._pricing_next_fetch:
                return self._pricing
            self._pricing_next_fetch = time.monotonic() + PRICING_RETRY_SECS
            try:
                async with self._session.get(
                    f"{self.upstream}/models", timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    resp.raise_for_status()
                    pricing = parse_model_pricing(await resp.json(content_type=None))
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                log.warning("openrouter: model price list fetch failed: %s", type(e).__name__)
                return self._pricing
            if pricing:
                self._pricing = pricing
                self._pricing_next_fetch = time.monotonic() + PRICING_TTL_SECS
            return self._pricing


def _error(status: int, message: str) -> web.Response:
    """Error body in OpenRouter's own shape, so clients surface the message."""
    return web.json_response(
        {"error": {"code": status, "message": f"cc-buddy-bridge proxy: {message}"}}, status=status,
    )
