import asyncio

from cc_buddy_bridge import test_telemetry as tt


def test_sample_packets():
    (_, claude), (_, router) = tt.sample_packets(now=1000.0)
    assert (claude["provider"], claude["model"]) == ("anthropic", "claude-opus-4-6")
    assert (claude["allow_5h_pct"], claude["allow_7d_pct"], claude["allow_reset"]) == (42, 17, 8200)
    assert (router["provider"], router["model"]) == ("openrouter", "anthropic/claude-sonnet-4.6")
    assert (router["allow_5h_pct"], router["allow_7d_pct"], router["allow_reset"]) == (-1, -1, -1)
    assert router["cost_cad"] > 0


def test_send_cycles_alternates_and_stops_on_failure():
    class Fake:
        def __init__(self, ok):
            self.ok, self.sent = ok, []

        async def send(self, obj):
            self.sent.append(obj)
            return self.ok

    good = Fake(True)
    assert asyncio.run(tt._send_cycles(good, 0.001, 2))
    assert [p.get("provider") for p in good.sent] == [None, "anthropic", "openrouter"] + ["anthropic", "openrouter"]
    assert not asyncio.run(tt._send_cycles(Fake(False), 0.001, 1))
