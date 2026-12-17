import asyncio
import contextlib
import json

import pytest

from rfqbot.sources.mock_server import MockRfqServer, drop, freeze, garbage, send
from rfqbot.sources.rfq_ws import AuthFailed, Credentials, ForbiddenOutbound, RfqFeed, backoff_s

CREDS = Credentials("key-1", "SECRET-VALUE", "PASS-VALUE", "0xsigner", "0xmaker", 3)
RFQ = {"type": "RFQ_REQUEST", "rfq_id": "r1"}


async def run_feed(server, until, **kw):
    """Run the feed until the condition holds, then stop it."""
    messages, gaps = [], []
    feed = RfqFeed(server.url, CREDS, lambda p, ms, conn: messages.append((p, conn)),
                   lambda a, b: gaps.append((a, b)), min_backoff_s=0.01, **kw)
    task = asyncio.create_task(feed.run())
    try:
        async with asyncio.timeout(5):
            while not until(messages, gaps):
                if task.done():
                    task.result()
                await asyncio.sleep(0.005)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, AuthFailed):
            await task
    return messages, gaps


async def test_auth_is_first_message_and_matches_schema():
    async with MockRfqServer([[send(RFQ)]]) as server:
        await run_feed(server, lambda m, g: m)
    assert server.received[0] == {
        "type": "auth",
        "auth": {"apiKey": "key-1", "secret": "SECRET-VALUE", "passphrase": "PASS-VALUE"},
        "identity": {"signer_address": "0xsigner", "maker_address": "0xmaker", "signature_type": 3},
    }
    assert len(server.received) == 1


@pytest.mark.parametrize("kind", ["RFQ_QUOTE", "RFQ_QUOTE_CANCEL", "RFQ_CONFIRMATION_RESPONSE", "other"])
async def test_any_outbound_type_except_auth_raises_forbidden(kind):
    sent = []

    class Socket:
        async def send(self, data):
            sent.append(data)

    feed = RfqFeed("ws://unused", CREDS, lambda *a: None, lambda *a: None)
    with pytest.raises(ForbiddenOutbound):
        await feed._send(Socket(), {"type": kind})
    assert sent == []


async def test_reconnects_and_reauthenticates_after_drop():
    async with MockRfqServer([[send(RFQ), drop()], [send({**RFQ, "rfq_id": "r2"})]]) as server:
        messages, _ = await run_feed(server, lambda m, g: len(m) == 2)
    assert [json.loads(p)["rfq_id"] for p, _ in messages] == ["r1", "r2"]
    assert messages[0][1] != messages[1][1]
    assert [m["type"] for m in server.received] == ["auth", "auth"]


async def test_drop_reports_one_gap_with_start_and_end():
    async with MockRfqServer([[send(RFQ), drop()], [send(RFQ)]]) as server:
        _, gaps = await run_feed(server, lambda m, g: len(m) == 2)
    assert len(gaps) == 1 and gaps[0][0] < gaps[0][1]


async def test_frozen_connection_counts_as_a_gap_and_reconnects():
    async with MockRfqServer([[send(RFQ), freeze()], [send(RFQ)]]) as server:
        _, gaps = await run_feed(server, lambda m, g: len(m) == 2, ping_every_s=0.05, dead_after_s=0.2)
    assert len(gaps) == 1 and gaps[0][1] - gaps[0][0] >= 200


async def test_computer_sleep_counts_as_a_gap():
    clock = {"ms": 1_000_000}
    async with MockRfqServer([[send(RFQ)], [send(RFQ)]]) as server:
        def until(messages, gaps):
            if len(messages) == 1:
                clock["ms"] = 1_000_000 + 3_600_000
            return len(messages) == 2

        _, gaps = await run_feed(server, until, now_ms=lambda: clock["ms"], ping_every_s=0.02)
    assert gaps == [(1_000_000, 4_600_000)]


async def test_quiet_but_healthy_connection_is_not_a_gap():
    async with MockRfqServer([[send(RFQ)]]) as server:
        start = asyncio.get_running_loop().time()
        _, gaps = await run_feed(server, lambda m, g: asyncio.get_running_loop().time() - start > 0.4,
                                 ping_every_s=0.03, dead_after_s=0.15)
    assert gaps == []


async def test_auth_refused_raises_and_does_not_retry():
    async with MockRfqServer([], accept_auth=False) as server:
        with pytest.raises(AuthFailed, match="invalid credentials"):
            await run_feed(server, lambda m, g: False)
    assert len(server.received) == 1


async def test_garbage_message_is_passed_on_raw_and_feed_continues():
    async with MockRfqServer([[garbage("not json{"), send(RFQ)]]) as server:
        messages, _ = await run_feed(server, lambda m, g: len(m) == 2)
    assert messages[0][0] == "not json{"


def test_backoff_grows_from_1s_and_is_capped_at_60s():
    assert [backoff_s(n, rand=1.0) for n in range(8)] == [1, 2, 4, 8, 16, 32, 60, 60]
    assert backoff_s(3, rand=0.0) == 4


def test_credentials_repr_contains_no_secret():
    assert "SECRET-VALUE" not in repr(CREDS) and "PASS-VALUE" not in str(CREDS) and "key-1" not in repr(CREDS)
