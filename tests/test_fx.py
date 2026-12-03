"""Tests for fx.py — Bank of Canada parsing, caching, fallbacks."""

from __future__ import annotations

import json
import time

import pytest

from cc_buddy_bridge import fx


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CC_BUDDY_USD_CAD_RATE", raising=False)
    # Never hit the network from tests unless a test patches this itself.
    monkeypatch.setattr(fx, "_fetch", lambda: pytest.fail("unexpected network fetch"))


BOC_SAMPLE = {
    "seriesDetail": {"FXUSDCAD": {"label": "USD/CAD"}},
    "observations": [{"d": "2026-12-02", "FXUSDCAD": {"v": "1.4012"}}],
}


def test_parse_boc_sample():
    assert fx.parse_boc(BOC_SAMPLE) == (1.4012, "2026-12-02")


def test_parse_boc_picks_newest_row():
    payload = {"observations": [
        {"d": "2026-12-02", "FXUSDCAD": {"v": "1.41"}},
        {"d": "2026-11-28", "FXUSDCAD": {"v": "1.39"}},
    ]}
    assert fx.parse_boc(payload) == (1.41, "2026-12-02")


@pytest.mark.parametrize("payload", [
    None, [], {}, {"observations": []},
    {"observations": [{"d": "x", "FXUSDCAD": {"v": "abc"}}]},
    {"observations": [{"d": "x", "FXUSDCAD": {"v": "71.4"}}]},  # insane
])
def test_parse_boc_rejects_garbage(payload):
    assert fx.parse_boc(payload) is None


def test_env_override_wins_without_network(monkeypatch):
    monkeypatch.setenv("CC_BUDDY_USD_CAD_RATE", "1.35")
    assert fx.usd_to_cad() == fx.Rate(1.35, "env")


def test_invalid_env_override_ignored(monkeypatch):
    monkeypatch.setenv("CC_BUDDY_USD_CAD_RATE", "lots")
    monkeypatch.setattr(fx, "_fetch", lambda: None)
    assert fx.usd_to_cad().source == "fallback"


def test_fetch_success_is_cached(monkeypatch):
    calls = []

    def fake():
        calls.append(1)
        return 1.4012, "2026-12-02"

    monkeypatch.setattr(fx, "_fetch", fake)
    first = fx.usd_to_cad()
    second = fx.usd_to_cad()
    assert first == fx.Rate(1.4012, "boc", "2026-12-02")
    assert second == fx.Rate(1.4012, "cache", "2026-12-02")
    assert len(calls) == 1


def test_stale_cache_used_when_fetch_fails(monkeypatch):
    path = fx._cache_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "rate": 1.38, "as_of": "2026-11-01", "fetched_at": time.time() - 3 * 86400,
    }))
    monkeypatch.setattr(fx, "_fetch", lambda: None)
    assert fx.usd_to_cad() == fx.Rate(1.38, "stale-cache", "2026-11-01")


def test_fallback_when_nothing_available(monkeypatch):
    monkeypatch.setattr(fx, "_fetch", lambda: None)
    assert fx.usd_to_cad() == fx.Rate(fx.FALLBACK_USD_CAD, "fallback")


def test_fetch_exception_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("kaboom")

    monkeypatch.setattr(fx, "_fetch", boom)
    assert fx.usd_to_cad().source == "fallback"
