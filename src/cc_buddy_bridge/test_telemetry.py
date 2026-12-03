"""``cc-buddy-bridge test-telemetry``: send sample heartbeats to the stick.

Packets are built with the same State + build_heartbeat path the daemon uses,
so what the firmware parses here is what it will get in real use. Connects
directly over BLE, so the daemon must be stopped (the stick takes one central,
and live heartbeats would overwrite the samples).
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Any, Optional

from .ble import BuddyBLE
from .ipc import make_transport
from .protocol import build_heartbeat, build_time_sync
from .state import State

CONNECT_TIMEOUT_SECS = 45.0
RESEND_SECS = 5.0  # well inside the daemon's 10 s keepalive


def sample_packets(now: Optional[float] = None) -> list[tuple[str, dict[str, Any]]]:
    now = time.time() if now is None else now

    claude = State()
    claude.set_tokens(1_234_567, 45_678, cost_cumulative=12.34, cost_today=3.21)
    claude.set_model("claude-opus-4-6", "anthropic")
    claude.set_allowance(42, 17, int(now) + 2 * 3600, int(now) + 3 * 86400)

    openrouter = State()
    openrouter.set_tokens(89_012, 3_456, cost_cumulative=0.87, cost_today=0.12)
    openrouter.set_external_model("anthropic/claude-sonnet-4.6", "openrouter", at=now)

    return [
        ("Claude Code", build_heartbeat(claude, msg="test: claude")),
        ("OpenRouter", build_heartbeat(openrouter, msg="test: openrouter")),
    ]


async def _send_cycles(ble: BuddyBLE, interval: float, cycles: int) -> bool:
    """``cycles=0`` repeats until interrupted. False if a write fails."""
    if not await ble.send(build_time_sync()):
        return False
    done = 0
    while cycles == 0 or done < cycles:
        for label, packet in sample_packets():
            print(f"\n{label}: {json.dumps(packet)}", flush=True)
            remaining = interval
            while remaining > 0:
                if not await ble.send(packet):
                    return False
                step = min(RESEND_SECS, remaining)
                await asyncio.sleep(step)
                remaining -= step
        done += 1
    return True


async def _run(name_prefix: str, address: Optional[str], interval: float, cycles: int) -> int:
    async def _ignore(_obj: dict[str, Any]) -> None:
        pass

    ble = BuddyBLE(on_message=_ignore, name_prefix=name_prefix, address=address)
    link = asyncio.create_task(ble.run())
    try:
        print(f"connecting to {address or name_prefix + '*'} ...", flush=True)
        try:
            await asyncio.wait_for(ble.wait_connected(), CONNECT_TIMEOUT_SECS)
        except asyncio.TimeoutError:
            print(
                "cc-buddy-bridge: no connection. Check the buddy is powered and advertising; "
                "if BlueZ already holds it, run `bluetoothctl disconnect <address>` and retry.",
                file=sys.stderr,
            )
            return 2
        if not await _send_cycles(ble, interval, cycles):
            print("cc-buddy-bridge: BLE write failed", file=sys.stderr)
            return 2
        return 0
    finally:
        await ble.stop()
        link.cancel()
        await asyncio.gather(link, return_exceptions=True)


def run(name_prefix: str, address: Optional[str], interval: float, cycles: int,
        dry_run: bool = False, socket_path: Optional[str] = None) -> int:
    if not interval > 0 or cycles < 0:
        print("cc-buddy-bridge: --interval must be > 0 and --cycles >= 0", file=sys.stderr)
        return 2
    if dry_run:
        for label, packet in sample_packets():
            print(f"{label}: {json.dumps(packet)}")
        return 0
    if make_transport(socket_path).is_in_use():
        print(
            "cc-buddy-bridge: the daemon is running and owns the BLE link. Stop it first "
            "(e.g. `systemctl --user stop cc-buddy-bridge.service`).",
            file=sys.stderr,
        )
        return 2
    try:
        return asyncio.run(_run(name_prefix, address, interval, cycles))
    except KeyboardInterrupt:
        return 0
