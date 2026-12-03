"""End-to-end: client → proxy → fake upstream, over real loopback sockets.

Uses asyncio.run() rather than pytest-asyncio, like test_ble_radio_reset.py.
"""

import asyncio
import json

import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web  # noqa: E402

from cc_buddy_bridge.openrouter import OpenRouterTracker  # noqa: E402
from cc_buddy_bridge.openrouter_proxy import OpenRouterProxy, api_path  # noqa: E402
from cc_buddy_bridge.state import State  # noqa: E402

MODEL = "vendor/model"
USAGE = {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.002}
FIRST = f"data: {json.dumps({'model': MODEL, 'choices': []})}\n\n".encode()
LAST = f"data: {json.dumps({'model': MODEL, 'usage': USAGE})}\n\ndata: [DONE]\n\n".encode()


class Harness:
    def __init__(self):
        self.state = State()
        self.release = asyncio.Event()
        self.seen = []

    async def upstream(self, request):
        self.seen.append((request.method, request.path_qs, request.headers.get("Authorization"),
                          await request.read()))
        mode = request.query.get("mode", "json")
        if request.path.endswith("/models"):
            return web.json_response({"data": [{"id": MODEL, "pricing": {"prompt": "0.001", "completion": "0.01"}}]})
        if mode == "429":
            return web.json_response({"error": {"code": 429, "message": "slow down"}}, status=429)
        if mode == "nocost":
            return web.json_response({"model": MODEL, "usage": {"prompt_tokens": 10, "completion_tokens": 4}})
        if mode == "json":
            return web.json_response({"model": MODEL, "usage": USAGE})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(FIRST)
        await self.release.wait()
        if mode == "truncate":
            request.transport.close()
            return resp
        await resp.write(LAST)
        return resp


def run(scenario):
    async def main():
        h = Harness()
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", h.upstream)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        upstream = f"http://127.0.0.1:{runner.addresses[0][1]}/api/v1"
        proxy = OpenRouterProxy(OpenRouterTracker(h.state, lambda: None), port=0, upstream=upstream)
        await proxy.start()
        try:
            async with aiohttp.ClientSession(f"http://127.0.0.1:{proxy.port}") as client:
                await scenario(h, client)
        finally:
            h.release.set()
            await proxy.stop()
            await runner.cleanup()

    asyncio.run(asyncio.wait_for(main(), timeout=20))


async def _until(predicate):
    while not predicate():
        await asyncio.sleep(0.01)


def test_api_path():
    for raw in ("/api/v1/chat/completions", "/v1/chat/completions", "/chat/completions"):
        assert api_path(raw) == "chat/completions"
    assert api_path("/v1") == ""
    assert api_path("/v1beta/x") == "v1beta/x"


def test_streaming_is_busy_until_finished():
    async def scenario(h, client):
        async with client.post("/v1/chat/completions?mode=sse", data=b'{"stream":true}',
                               headers={"Authorization": "Bearer sk-test"}) as resp:
            first = await resp.content.readexactly(len(FIRST))  # relayed before the end
            assert h.state.running_count == 1
            assert (h.state.model, h.state.provider) == (MODEL, "openrouter")
            h.release.set()
            assert first + await resp.read() == FIRST + LAST
        await _until(lambda: h.state.running_count == 0)
        assert h.state.tokens_today == 4
        assert h.state.cost_today == 0.002
        assert h.seen == [("POST", "/api/v1/chat/completions?mode=sse", "Bearer sk-test", b'{"stream":true}')]

    run(scenario)


def test_non_streaming():
    async def scenario(h, client):
        async with client.post("/api/v1/chat/completions", json={"model": MODEL}) as resp:
            assert (await resp.json())["usage"] == USAGE
        await _until(lambda: h.state.running_count == 0)
        assert (h.state.tokens_today, h.state.cost_today) == (4, 0.002)

    run(scenario)


def test_missing_cost_is_priced_from_model_list():
    async def scenario(h, client):
        async with client.post("/v1/chat/completions?mode=nocost", json={}) as resp:
            await resp.read()
        await _until(lambda: h.state.tokens_today)
        assert abs(h.state.cost_today - (10 * 0.001 + 4 * 0.01)) < 1e-12

    run(scenario)


def test_upstream_error_is_relayed_and_not_counted():
    async def scenario(h, client):
        async with client.post("/v1/chat/completions?mode=429", json={}) as resp:
            assert resp.status == 429
            assert (await resp.json())["error"]["message"] == "slow down"
        await _until(lambda: h.state.running_count == 0)
        assert h.state.cost_today == 0
        assert h.state.provider == ""

    run(scenario)


def test_untracked_paths_pass_through_without_going_busy():
    async def scenario(h, client):
        async with client.get("/v1/models") as resp:
            assert (await resp.json())["data"][0]["id"] == MODEL
        assert h.state.provider == ""
        assert h.seen[0][1] == "/api/v1/models"

    run(scenario)


def test_client_disconnect_returns_to_idle():
    async def scenario(h, client):
        resp = await client.post("/v1/chat/completions?mode=sse", json={})
        await resp.content.readexactly(len(FIRST))
        assert h.state.running_count == 1
        resp.close()  # upstream is still blocked on h.release
        await _until(lambda: h.state.running_count == 0)

    run(scenario)


def test_truncated_upstream_stream_is_not_presented_as_complete():
    async def scenario(h, client):
        async with client.post("/v1/chat/completions?mode=truncate", json={}) as resp:
            await resp.content.readexactly(len(FIRST))
            h.release.set()
            with pytest.raises(aiohttp.ClientError):
                await resp.read()
        await _until(lambda: h.state.running_count == 0)

    run(scenario)


def test_unreachable_upstream_gives_502():
    async def main():
        state = State()
        proxy = OpenRouterProxy(OpenRouterTracker(state, lambda: None), port=0,
                                upstream="http://127.0.0.1:1/api/v1")
        await proxy.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(f"http://127.0.0.1:{proxy.port}/v1/chat/completions", json={}) as resp:
                    assert resp.status == 502
        finally:
            await proxy.stop()
        assert state.running_count == 0

    asyncio.run(asyncio.wait_for(main(), timeout=20))
