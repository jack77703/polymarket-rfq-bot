import asyncio
import json

import httpx
import pytest
from websockets.asyncio.server import serve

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


@pytest.mark.parametrize("uptime_s, expected", [(0.1, [0, 0, 0]), (0, [1, 2, 3])])
async def test_book_stream_waits_longer_unless_the_connection_was_stable(monkeypatch, uptime_s, expected):
    """A server that answers and then drops us at once must not be retried every second."""
    waits, done = [], asyncio.Event()

    def backoff(attempt):
        waits.append(attempt)
        if len(waits) == 3:
            done.set()
        return 0

    async def send_one_book_then_drop(ws):
        await ws.recv()
        await ws.send(json.dumps({"event_type": "book", "asset_id": "t", "bids": [], "asks": []}))
        await asyncio.sleep(uptime_s)

    async with serve(send_one_book_then_drop, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(module, "BOOK_WS", f"ws://127.0.0.1:{port}")
        monkeypatch.setattr(module, "backoff_s", backoff)
        stream = module.BookStream(lambda message: None, lambda tokens: None, stable_after_s=0.08)
        stream.add({"t"})
        task = asyncio.create_task(stream.run())
        async with asyncio.timeout(5):
            await done.wait()
        task.cancel()
    assert waits[:3] == expected


async def test_order_book_requests_are_retried(monkeypatch):
    calls = []

    async def no_wait(_):
        pass

    async def post(url, json):
        calls.append(url)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(429 if len(calls) == 2 else 200, json=[{"asset_id": "t"}],
                              headers={"Retry-After": "Sat, 19 Dec 2026 12:00:00 GMT"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(module.asyncio, "sleep", no_wait)
    client = module.PolymarketClient()
    monkeypatch.setattr(client.http, "post", post)
    assert await client.books(["t"]) == [{"asset_id": "t"}] and len(calls) == 3


async def test_book_stream_stops_following_removed_tokens(monkeypatch):
    got, stream = [], module.BookStream(lambda message: None, lambda tokens: None)

    async def listen(ws):
        async for text in ws:
            got.append(json.loads(text))

    async with serve(listen, "127.0.0.1", 0) as server:
        monkeypatch.setattr(module, "BOOK_WS", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        stream.add({"a", "b"})
        task = asyncio.create_task(stream.run())
        async with asyncio.timeout(5):
            while len(got) < 1:
                await asyncio.sleep(0.01)
            stream.remove({"a"})
            while len(got) < 2:
                await asyncio.sleep(0.01)
        task.cancel()
    assert got == [{"assets_ids": ["a", "b"], "initial_dump": True, "type": "market"},
                   {"assets_ids": ["a"], "operation": "unsubscribe"}]


async def test_book_stream_subscribes_in_groups(monkeypatch):
    """The server silently sends no starting books when one message asks for about 1,000 tokens."""
    got, stream = [], module.BookStream(lambda message: None, lambda tokens: None)

    async def listen(ws):
        async for text in ws:
            got.append(json.loads(text))

    async with serve(listen, "127.0.0.1", 0) as server:
        monkeypatch.setattr(module, "BOOK_WS", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        stream.add({f"t{i}" for i in range(1_200)})
        task = asyncio.create_task(stream.run())
        async with asyncio.timeout(5):
            while len(got) < 3:
                await asyncio.sleep(0.01)
        task.cancel()
    assert [len(m["assets_ids"]) for m in got] == [500, 500, 200] and all(m["initial_dump"] for m in got)
    assert [(m.get("type"), m.get("operation")) for m in got] == [("market", None), (None, "subscribe"), (None, "subscribe")]


async def test_after_a_reconnect_a_book_counts_only_once_its_full_copy_arrives(monkeypatch):
    """Changes were missed while disconnected, so updating or confirming the old book would keep wrong prices."""
    seen, alive = [], asyncio.Queue()
    stream = module.BookStream(seen.append, alive.put_nowait)
    change = {"event_type": "price_change", "price_changes": [
        {"asset_id": t, "price": "0.5", "size": "1", "side": "BUY"} for t in ("has book", "no book")]}

    async def send(ws):
        await ws.recv()
        await ws.send(json.dumps([{"event_type": "book", "asset_id": "has book", "bids": [], "asks": []}]))
        await ws.send(json.dumps(change))
        await ws.send("PONG")
        await asyncio.sleep(5)

    async with serve(send, "127.0.0.1", 0) as server:
        monkeypatch.setattr(module, "BOOK_WS", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        stream.add({"has book", "no book"})
        task = asyncio.create_task(stream.run())
        assert await asyncio.wait_for(alive.get(), 5) == {"has book"}
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert [c["asset_id"] for c in seen[1]["price_changes"]] == ["has book"]


async def test_book_stream_combines_new_tokens_into_one_message(monkeypatch):
    """One message per new token makes the server drop us with "command queue full"."""
    got, stream = [], module.BookStream(lambda message: None, lambda tokens: None, batch_s=0.1)

    async def listen(ws):
        async for text in ws:
            got.append(json.loads(text)["assets_ids"])

    async with serve(listen, "127.0.0.1", 0) as server:
        monkeypatch.setattr(module, "BOOK_WS", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        stream.add({"a"})
        task = asyncio.create_task(stream.run())
        async with asyncio.timeout(5):
            while not got:
                await asyncio.sleep(0.01)
            for token in "bcdef":
                stream.add({token})
                await asyncio.sleep(0.005)
            while len(got) < 2:
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.15)
        task.cancel()
    assert got == [["a"], list("bcdef")]
