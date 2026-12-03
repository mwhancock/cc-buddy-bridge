"""Tests for allowance.py — token discovery, response parsing, rate limiting."""

from __future__ import annotations

import json
import time

import pytest

from cc_buddy_bridge import allowance
from cc_buddy_bridge.allowance import Allowance, AllowancePoller, parse_usage


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CC_BUDDY_BRIDGE_NO_ALLOWANCE", raising=False)
    monkeypatch.delenv("CC_BUDDY_ALLOWANCE_POLL_SECS", raising=False)
    # Never touch a real keyring from tests.
    monkeypatch.setattr(allowance, "_token_from_secretstorage", lambda now: None)
    monkeypatch.setattr(allowance, "_token_from_secret_tool", lambda now: None)


def _write_creds(dir_, token="tok", expires_ms=None):
    dir_.mkdir(parents=True, exist_ok=True)
    if expires_ms is None:
        expires_ms = int((time.time() + 3600) * 1000)
    (dir_ / ".credentials.json").write_text(json.dumps({
        "claudeAiOauth": {"accessToken": token, "expiresAt": expires_ms},
    }))


# ---- token discovery ----

def test_reads_token_from_home_credentials(tmp_path):
    _write_creds(tmp_path / ".claude", token="abc")
    assert allowance.read_access_token() == "abc"


def test_claude_config_dir_takes_precedence(tmp_path, monkeypatch):
    _write_creds(tmp_path / ".claude", token="home")
    _write_creds(tmp_path / "alt", token="alt")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "alt"))
    assert allowance.read_access_token() == "alt"


def test_expired_token_is_ignored(tmp_path):
    _write_creds(tmp_path / ".claude", expires_ms=int((time.time() - 60) * 1000))
    assert allowance.read_access_token() is None


def test_missing_credentials_returns_none():
    assert allowance.read_access_token() is None


def test_malformed_credentials_returns_none(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / ".credentials.json").write_text("{not json")
    assert allowance.read_access_token() is None


def test_keyring_used_only_without_file(monkeypatch):
    monkeypatch.setattr(allowance, "_token_from_secretstorage", lambda now: "from-keyring")
    assert allowance.read_access_token() == "from-keyring"


def test_keyring_skipped_when_file_has_expired_token(tmp_path, monkeypatch):
    _write_creds(tmp_path / ".claude", expires_ms=1)
    monkeypatch.setattr(allowance, "_token_from_secretstorage", lambda now: "from-keyring")
    assert allowance.read_access_token() is None


# ---- response parsing ----

def test_parse_usage_happy_path():
    a = parse_usage({
        "five_hour": {"utilization": 37.6, "resets_at": "2026-12-03T18:00:00+00:00"},
        "seven_day": {"utilization": 12.0, "resets_at": "2026-12-08T00:00:00Z"},
    })
    assert a.five_hour_pct == 38
    assert a.seven_day_pct == 12
    assert a.five_hour_reset == 1796320800
    assert a.seven_day_reset == 1796688000
    assert a.ok


def test_parse_usage_null_window_is_zero_percent():
    a = parse_usage({"five_hour": None, "seven_day": {"utilization": 5, "resets_at": None}})
    assert a.five_hour_pct == 0
    assert a.five_hour_reset == -1
    assert a.seven_day_pct == 5
    assert a.seven_day_reset == -1


def test_parse_usage_clamps_and_rejects_garbage():
    a = parse_usage({
        "five_hour": {"utilization": 250},
        "seven_day": {"utilization": "lots", "resets_at": "yesterday"},
    })
    assert a.five_hour_pct == 100
    assert a.seven_day_pct == -1
    assert a.seven_day_reset == -1


def test_parse_usage_unexpected_shape_is_unknown():
    assert parse_usage({"error": "nope"}) == Allowance.unknown()


# ---- poller ----

def test_poller_reports_unknown_without_token(monkeypatch):
    called = []
    monkeypatch.setattr(allowance, "_fetch_usage", lambda tok: called.append(tok))
    a = AllowancePoller().get()
    assert (a.five_hour_pct, a.seven_day_pct) == (-1, -1)
    assert called == []  # no network without a token


def test_poller_reports_unknown_on_endpoint_failure(tmp_path, monkeypatch):
    _write_creds(tmp_path / ".claude")
    monkeypatch.setattr(allowance, "_fetch_usage", lambda tok: None)
    a = AllowancePoller().get()
    assert (a.five_hour_pct, a.seven_day_pct) == (-1, -1)


def test_poller_swallows_unexpected_exceptions(tmp_path, monkeypatch):
    _write_creds(tmp_path / ".claude")

    def boom(tok):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(allowance, "_fetch_usage", boom)
    assert AllowancePoller().get() == Allowance.unknown()


def test_poller_is_rate_limited(tmp_path, monkeypatch):
    _write_creds(tmp_path / ".claude")
    calls = []

    def fake(tok):
        calls.append(tok)
        return {"five_hour": {"utilization": 10}, "seven_day": {"utilization": 20}}

    monkeypatch.setattr(allowance, "_fetch_usage", fake)
    p = AllowancePoller(min_interval=180)
    first = p.get()
    second = p.get()
    assert len(calls) == 1
    assert first == second
    assert first.five_hour_pct == 10 and first.seven_day_pct == 20


def test_poller_disabled_skips_everything(tmp_path, monkeypatch):
    _write_creds(tmp_path / ".claude")
    monkeypatch.setenv("CC_BUDDY_BRIDGE_NO_ALLOWANCE", "1")
    monkeypatch.setattr(allowance, "_fetch_usage", lambda tok: pytest.fail("network hit"))
    assert AllowancePoller().get() == Allowance.unknown()


@pytest.mark.parametrize("raw,expected", [
    ("", allowance.DEFAULT_POLL_SECS),
    ("garbage", allowance.DEFAULT_POLL_SECS),
    ("nan", allowance.DEFAULT_POLL_SECS),
    ("10", allowance.MIN_POLL_SECS),
    ("200", 200.0),
    ("9999", allowance.MAX_POLL_SECS),
])
def test_poll_interval_clamped(monkeypatch, raw, expected):
    monkeypatch.setenv("CC_BUDDY_ALLOWANCE_POLL_SECS", raw)
    assert allowance.poll_interval() == expected
