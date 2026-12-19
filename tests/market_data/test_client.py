import asyncio
import json

import httpx
import pytest

from rfqbot.market_data import client as module


@pytest.fixture
def flaky(monkeypatch):
    """A client whose first requests fail with a dropped connection."""
    async def no_wait(_):
        pass

    def make(failures):
        calls = []

        async def get(url, params):
            calls.append(url)
            if len(calls) <= failures:
                raise httpx.ReadTimeout("slow")
            return httpx.Response(200, json={"data": 1}, request=httpx.Request("GET", url))

        client = module.PolymarketClient()
        monkeypatch.setattr(client.http, "get", get)
        return client, calls

    monkeypatch.setattr(module.asyncio, "sleep", no_wait)
    return make


async def test_a_dropped_connection_is_retried(flaky):
    client, calls = flaky(2)
    assert await client._get("http://x", {}) == {"data": 1} and len(calls) == 3


async def test_a_dead_connection_gives_up_with_the_real_error(flaky):
    client, calls = flaky(99)
    with pytest.raises(httpx.ReadTimeout):
        await client._get("http://x", {})
    assert len(calls) == 4


async def test_book_stream_reconnects_quickly_after_a_working_connection(monkeypatch):
    """Only failures in a row may lengthen the wait."""
    from websockets.asyncio.server import serve

    from rfqbot.market_data import client

    waits, done = [], asyncio.Event()

    def backoff(attempt):
        waits.append(attempt)
        if len(waits) == 4:
            done.set()
        return 0

    async def send_one_book_then_drop(ws):
        await ws.recv()
        await ws.send(json.dumps({"event_type": "book", "asset_id": "t", "bids": [], "asks": []}))

    async with serve(send_one_book_then_drop, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(client, "BOOK_WS", f"ws://127.0.0.1:{port}")
        monkeypatch.setattr(client, "backoff_s", backoff)
        stream = client.BookStream(lambda message: None, lambda tokens: None)
        stream.add({"t"})
        task = asyncio.create_task(stream.run())
        async with asyncio.timeout(5):
            await done.wait()
        server.close()
        while len(waits) < 12:  # nothing is listening now, so the wait must grow
            await asyncio.sleep(0.01)
        task.cancel()
    assert waits[:4] == [0, 0, 0, 0]
    assert waits[-1] == 5
