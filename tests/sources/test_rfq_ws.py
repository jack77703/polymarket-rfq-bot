import asyncio
import contextlib
import json

import pytest

from rfqbot.sources.mock_server import MockRfqServer, drop, freeze, garbage, send, wait
from rfqbot.sources.rfq_ws import (
    AuthFailed,
    Credentials,
    ForbiddenOutbound,
    RecorderFailed,
    RfqFeed,
    backoff_s,
)

CREDS = Credentials("key-1", "SECRET-VALUE", "PASS-VALUE", "0xsigner", "0xmaker", 3)
RFQ = {"type": "RFQ_REQUEST", "rfq_id": "r1"}


async def run_feed(server, until, **kw):
    """Run the feed until the condition holds, then stop it."""
    messages, gaps = [], []
    feed = RfqFeed(server.url, CREDS, lambda p, ms, conn: messages.append((p, conn)),
                   lambda a, b: gaps.append((a, b)), **{"min_backoff_s": 0.01, **kw})
    task = asyncio.create_task(feed.run())
    try:
        async with asyncio.timeout(5):
            while not until(messages, gaps):
                if task.done():
                    task.result()
                await asyncio.sleep(0.005)
        return list(messages), list(gaps)  # copied before stopping, because stopping opens a gap
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, AuthFailed):
            await task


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
    assert len(gaps) == 2 and gaps[0] == (gaps[1][0], None) and gaps[1][0] < gaps[1][1]


async def test_frozen_connection_counts_as_a_gap_and_reconnects():
    async with MockRfqServer([[send(RFQ), freeze()], [send(RFQ)]]) as server:
        _, gaps = await run_feed(server, lambda m, g: len(m) == 2, ping_every_s=0.05, dead_after_s=0.2)
    assert len(gaps) == 2 and gaps[1][1] - gaps[1][0] >= 200


async def test_computer_sleep_counts_as_a_gap():
    clock = {"ms": 1_000_000}
    async with MockRfqServer([[send(RFQ)], [send(RFQ)]]) as server:
        def until(messages, gaps):
            if len(messages) == 1:
                clock["ms"] = 1_000_000 + 3_600_000
            return len(messages) == 2

        _, gaps = await run_feed(server, until, now_ms=lambda: clock["ms"], ping_every_s=0.02)
    assert gaps == [(1_000_000, None), (1_000_000, 4_600_000)]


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


@pytest.mark.parametrize("reply", ["not json{", "[]", '{"type":"error","error":"internal"}'])
async def test_malformed_login_reply_is_retried(reply):
    async with MockRfqServer([[send(RFQ)]], auth_replies=[reply]) as server:
        messages, _ = await run_feed(server, lambda m, g: m)
    assert len(messages) == 1 and len(server.received) == 2


@pytest.mark.parametrize("status", [401, 403, 451])
async def test_refused_handshake_stops_the_feed(status):
    async with MockRfqServer([], http_status=[status]) as server:
        with pytest.raises(AuthFailed, match=str(status)):
            await run_feed(server, lambda m, g: False)


async def test_failed_reconnects_still_produce_one_gap():
    async with MockRfqServer([[send(RFQ), drop()], [send(RFQ)]], http_status=[None, 503, 503]) as server:
        _, gaps = await run_feed(server, lambda m, g: len(m) == 2)
    assert [end is None for _, end in gaps] == [True, False]


async def test_gap_is_opened_even_if_the_feed_never_comes_back():
    async with MockRfqServer([[send(RFQ), drop()]], http_status=[None, 403]) as server:
        gaps = []
        feed = RfqFeed(server.url, CREDS, lambda *a: None, lambda a, b: gaps.append((a, b)), min_backoff_s=0.01)
        with pytest.raises(AuthFailed):
            await feed.run()
    assert len(gaps) == 1 and gaps[0][1] is None


async def test_message_received_after_sleep_is_stored_before_reconnecting():
    clock = {"ms": 1_000_000}
    script = [send(RFQ), wait(0.1), send({**RFQ, "rfq_id": "after-sleep"})]
    async with MockRfqServer([script, []]) as server:
        def until(messages, gaps):
            if messages:
                clock["ms"] = 4_600_000
            return len(gaps) == 2

        messages, gaps = await run_feed(server, until, now_ms=lambda: clock["ms"])
    assert json.loads(messages[1][0])["rfq_id"] == "after-sleep"
    assert gaps[0] == (1_000_000, None)


async def test_clock_moving_backwards_never_gives_an_inverted_gap():
    clock = {"ms": 10_000_000}
    async with MockRfqServer([[send(RFQ), wait(0.05), drop()], []]) as server:
        def until(messages, gaps):
            if messages:
                clock["ms"] = 9_940_000
            return len(gaps) == 2

        _, gaps = await run_feed(server, until, now_ms=lambda: clock["ms"])
    assert gaps[1][1] >= gaps[1][0]


@pytest.mark.parametrize("error", [RuntimeError("x"), OSError("disk"), TimeoutError()])
async def test_storage_error_stops_the_feed_instead_of_reconnecting(error):
    def fail(*args):
        raise error

    async with MockRfqServer([[send(RFQ)]]) as server:
        feed = RfqFeed(server.url, CREDS, fail, lambda *a: None, min_backoff_s=0.01)
        async with asyncio.timeout(2):
            with pytest.raises(RecorderFailed):
                await feed.run()
    assert len(server.received) == 1


async def test_backoff_grows_when_the_gateway_accepts_login_then_drops():
    delays = []

    async def record_delay(seconds):
        delays.append(seconds)

    async with MockRfqServer([[drop()]] * 6) as server:
        await run_feed(server, lambda m, g: len(delays) >= 5, min_backoff_s=1.0, sleep=record_delay)
    assert delays[4] >= 8 and delays[0] <= 1


async def test_stopping_the_feed_opens_a_gap():
    async with MockRfqServer([[send(RFQ)]]) as server:
        got, gaps = [], []
        feed = RfqFeed(server.url, CREDS, lambda *a: got.append(a), lambda a, b: gaps.append((a, b)))
        task = asyncio.create_task(feed.run())
        while not got:
            await asyncio.sleep(0.005)
        assert gaps == []
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert len(gaps) == 1 and gaps[0][1] is None


async def test_restart_closes_the_gap_left_by_the_last_run():
    async with MockRfqServer([[send(RFQ)]]) as server:
        _, gaps = await run_feed(server, lambda m, g: m, down_since_ms=500)
    assert len(gaps) == 1 and gaps[0][0] == 500 and gaps[0][1] > 500


async def test_requests_that_arrive_before_the_login_reply_are_kept():
    """The real gateway starts broadcasting as soon as the socket opens."""
    async with MockRfqServer([[send({**RFQ, "rfq_id": "r2"})]], before_auth=[RFQ]) as server:
        messages, gaps = await run_feed(server, lambda m, g: len(m) == 2)
    assert [json.loads(p)["rfq_id"] for p, _ in messages] == ["r1", "r2"]
    assert gaps == [] and len(server.received) == 1


async def test_login_refused_after_early_requests_still_stops_the_feed():
    async with MockRfqServer([], accept_auth=False, before_auth=[RFQ]) as server:
        with pytest.raises(AuthFailed, match="invalid credentials"):
            await run_feed(server, lambda m, g: False)
    assert len(server.received) == 1
