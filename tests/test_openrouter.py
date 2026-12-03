"""OpenRouter parser, pricing fallback, ledger, config, and state transitions."""

import json

from cc_buddy_bridge.config import OpenRouterProxyConfig, load_openrouter_config
from cc_buddy_bridge.openrouter import (
    CompletionUsage,
    OpenRouterTracker,
    ResponseParser,
    cost_from_pricing,
    parse_model_pricing,
    request_model,
)
from cc_buddy_bridge.protocol import build_heartbeat
from cc_buddy_bridge.state import State
from cc_buddy_bridge.usage_ledger import UsageLedger

MODEL = "openai/gpt-4o-mini"
USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "total_tokens": 120,
    "prompt_tokens_details": {"cached_tokens": 40},
    "cost": 0.00123,
}


def _sse(*events, newline="\n"):
    out = f": OPENROUTER PROCESSING{newline}{newline}"
    for e in events:
        out += f"data: {e if isinstance(e, str) else json.dumps(e)}{newline}{newline}"
    return out.encode()


STREAM = (
    {"model": MODEL, "choices": [{"delta": {"content": "héllo 中"}}], "usage": None},
    {"model": MODEL, "choices": [{"delta": {}, "finish_reason": "stop"}]},
    {"model": MODEL, "choices": [{"delta": {}, "finish_reason": "stop"}], "usage": USAGE},
    "[DONE]",
)


def _parse(data, streaming, step=None):
    p = ResponseParser(streaming=streaming)
    step = step or len(data) or 1
    for i in range(0, len(data), step):
        p.feed(data[i:i + step])
    p.close()
    return p


# ---- parser ----

def test_stream_at_every_chunk_size_and_line_ending():
    for newline in ("\n", "\r\n"):
        data = _sse(*STREAM, newline=newline)
        for step in (1, 3, 7, 64, len(data)):
            u = _parse(data, streaming=True, step=step).usage
            assert (u.model, u.prompt_tokens, u.completion_tokens, u.cached_tokens) == (MODEL, 100, 20, 40)
            assert u.cost == 0.00123
            assert u.has_usage


def test_non_streaming_response_with_leading_keepalive_whitespace():
    body = b"\n\n   " + json.dumps({"model": MODEL, "choices": [], "usage": USAGE}).encode()
    u = _parse(body, streaming=False, step=5).usage
    assert (u.model, u.prompt_tokens, u.completion_tokens, u.cost) == (MODEL, 100, 20, 0.00123)


def test_stream_cut_off_without_trailing_newline():
    data = f"data: {json.dumps({'model': MODEL, 'usage': USAGE})}".encode()
    assert _parse(data, streaming=True).usage.cost == 0.00123


def test_mid_stream_error():
    p = _parse(_sse(STREAM[0], {"model": MODEL, "error": {"code": 502, "message": "boom"}}), streaming=True)
    assert p.error == "502: boom"
    assert p.usage.model == MODEL
    assert not p.usage.has_usage


def test_garbage_is_ignored():
    for data, streaming in ((b"data: {not json\n\ndata: [1]\n\n", True), (b"<html>", False), (b"", False)):
        assert not _parse(data, streaming).usage.has_usage


def test_missing_or_bad_cost_is_none_but_zero_is_kept():
    def cost(**usage):
        return _parse(json.dumps({"usage": usage}).encode(), streaming=False).usage.cost

    assert cost(prompt_tokens=1) is None
    assert cost(cost=-1) is None
    assert cost(cost=0) == 0.0  # free models


# ---- pricing fallback ----

PRICES = {"prompt": "0.001", "completion": "0.002", "input_cache_read": "0.0001"}


def test_cost_from_pricing():
    usage = CompletionUsage(prompt_tokens=100, completion_tokens=20, cached_tokens=40)
    assert abs(cost_from_pricing(usage, PRICES) - (60 * 0.001 + 40 * 0.0001 + 20 * 0.002)) < 1e-12
    assert cost_from_pricing(usage, None) is None
    assert cost_from_pricing(usage, {"prompt": "-1", "completion": "-1"}) is None


def test_parse_model_pricing_indexes_id_and_slug():
    index = parse_model_pricing({"data": [
        {"id": "a/b", "canonical_slug": "a/b-2026", "pricing": PRICES}, {"id": "no-price"}, "junk",
    ]})
    assert index == {"a/b": PRICES, "a/b-2026": PRICES}
    assert parse_model_pricing(None) == {}


# ---- state transitions ----

def _tracker():
    state = State()
    changes = []
    clock = [1000.0]
    return OpenRouterTracker(state, lambda: changes.append(state.running_count),
                             clock=lambda: clock[0]), state, changes, clock


def test_busy_then_idle():
    tracker, state, changes, _ = _tracker()
    assert (state.running_count, state.total) == (0, 0)
    tracker.request_started("r1")
    tracker.request_started("r2")
    assert (state.running_count, state.total) == (2, 2)
    assert build_heartbeat(state)["running"] == 2
    tracker.request_finished("r1")
    assert state.running_count == 1
    tracker.request_finished("r2")
    tracker.request_finished("r2")  # idempotent
    assert (state.running_count, state.total) == (0, 0)
    assert changes == [1, 2, 1, 0, 0]
    assert build_heartbeat(state)["msg"] == "no sessions"


def test_openrouter_does_not_disturb_claude_sessions():
    tracker, state, _, _ = _tracker()
    state.session_start("cc")
    state.turn_begin("cc")
    tracker.request_started("r")
    assert (state.running_count, state.total) == (2, 2)
    tracker.request_finished("r")
    assert (state.running_count, state.total) == (1, 1)


def test_usage_adds_to_claude_totals_and_survives_tailer_updates():
    tracker, state, _, _ = _tracker()
    state.set_tokens(1000, 100, cost_cumulative=2.0, cost_today=1.0)
    tracker.usage_recorded(CompletionUsage(model=MODEL, prompt_tokens=100, completion_tokens=20), 0.5)
    state.set_tokens(1100, 200, cost_cumulative=3.0, cost_today=2.0)  # tailer recompute
    assert (state.tokens_cumulative, state.tokens_today) == (1120, 220)
    assert (state.cost_cumulative, state.cost_today) == (3.5, 2.5)
    assert state.external_usage.today["prompt_tokens"] == 100


def test_provider_follows_latest_activity_and_allowance_is_hidden():
    tracker, state, _, clock = _tracker()
    state.set_model("claude-sonnet-4-5", "anthropic", at=900.0)
    state.set_allowance(42, 7, 111, 222)

    tracker.model_seen(MODEL)
    hb = build_heartbeat(state)
    assert (hb["model"], hb["provider"]) == (MODEL, "openrouter")
    assert (hb["allow_5h_pct"], hb["allow_7d_pct"], hb["allow_reset"]) == (-1, -1, -1)
    assert state.allow_7d_reset == -1

    # The allowance loop refreshing mid-way must not leak through.
    state.set_allowance(43, 8, 111, 222)
    assert state.allow_5h_pct == -1

    # A tailer event with no newer Claude record keeps OpenRouter showing.
    state.set_model("claude-sonnet-4-5", "anthropic", at=900.0)
    assert state.provider == "openrouter"

    state.set_model("claude-sonnet-4-5", "anthropic", at=clock[0] + 1)
    assert (state.provider, state.allow_5h_pct, state.allow_7d_reset) == ("anthropic", 43, 222)


def test_request_model():
    assert request_model(b'{"model": "a/b", "stream": true}') == "a/b"
    for body in (b"", b"{nope", b"[1]", b'{"model": 3}', b"{}"):
        assert request_model(body) == ""


def test_busy_packet_already_names_openrouter():
    tracker, state, _, _ = _tracker()
    state.set_model("claude-sonnet-4-5", "anthropic", at=900.0)
    state.set_allowance(42, 7, 111, 222)
    tracker.request_started("r", MODEL)
    hb = build_heartbeat(state)
    assert (hb["running"], hb["model"], hb["provider"]) == (1, MODEL, "openrouter")
    assert (hb["allow_5h_pct"], hb["allow_7d_pct"]) == (-1, -1)


def test_heartbeat_reports_openrouter_cost_in_cad():
    tracker, state, _, _ = _tracker()
    state.usd_to_cad = 1.4
    tracker.usage_recorded(CompletionUsage(model=MODEL, completion_tokens=20), 2.0)
    hb = build_heartbeat(state)
    assert (hb["cost_cad"], hb["tokens_used"]) == (2.8, 20)


# ---- ledger ----

def test_ledger_persists_and_rolls_over(tmp_path):
    path = tmp_path / "sub" / "usage.json"
    day = ["2026-01-01"]
    ledger = UsageLedger(path, today=lambda: day[0])
    ledger.record(10, 5, 0.25)

    reloaded = UsageLedger(path, today=lambda: day[0])
    assert reloaded.today == {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.25}

    day[0] = "2026-01-02"
    assert reloaded.today["cost"] == 0
    assert reloaded.cumulative["cost"] == 0.25
    assert UsageLedger(path, today=lambda: day[0]).today["completion_tokens"] == 0


def test_ledger_tolerates_corrupt_file(tmp_path):
    path = tmp_path / "usage.json"
    path.write_text("{nope")
    assert UsageLedger(path).cumulative["cost"] == 0


# ---- config ----

def test_config(tmp_path):
    path = tmp_path / "config.toml"
    assert load_openrouter_config(path) == OpenRouterProxyConfig(enabled=False, port=11435)
    path.write_text("[openrouter_proxy]\nenabled = true\nport = 12000\n")
    assert load_openrouter_config(path) == OpenRouterProxyConfig(enabled=True, port=12000)
    path.write_text('[openrouter_proxy]\nenabled = "false"\nport = 99999\n')
    assert load_openrouter_config(path) == OpenRouterProxyConfig()
    path.write_text("not = [toml")
    assert load_openrouter_config(path) == OpenRouterProxyConfig()
