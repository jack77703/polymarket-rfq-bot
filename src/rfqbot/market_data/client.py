"""Public, read-only Polymarket market data over HTTP and WebSocket."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from rfqbot.sources.rfq_ws import RecorderFailed, backoff_s

log = logging.getLogger(__name__)

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"
TOKENS_PER_SUBSCRIBE = 500  # with about 1,000 the server silently leaves out the starting books
BOOK_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"


def complete_periods(points: list[dict]) -> list[dict]:
    """Finished price periods, stamped with the time they ended, oldest first.

    The API also adds the latest price and, for finished markets, the final result. It stamps both just before
    the end of the requested window and gives them a resolution of 0 seconds. They must never be used as past
    prices. A period is stamped with its start but covers prices up to its end.
    """
    done = [{"timestamp": p["timestamp"] + p["resolution_seconds"], "price": float(p["price"])}
            for p in points if p["resolution_seconds"] > 0]
    return sorted(done, key=lambda p: p["timestamp"])


class PolymarketClient:
    def __init__(self):
        self.http = httpx.AsyncClient(timeout=10, headers={"User-Agent": "paper-rfq-bot"})

    async def _get(self, url: str, params) -> dict:
        return await self._retried(lambda: self.http.get(url, params=params))

    async def _retried(self, send: Callable) -> dict | list:
        for attempt in range(4):
            try:
                reply = await send()
            except httpx.TransportError:
                if attempt == 3:
                    raise
                await asyncio.sleep(2**attempt)
                continue
            if reply.status_code not in (429, 503):
                reply.raise_for_status()
                return reply.json()
            asked = reply.headers.get("Retry-After", "")  # seconds, or sometimes a date
            await asyncio.sleep(float(asked) if asked.isdigit() else 2**attempt)
        reply.raise_for_status()
        return {}

    async def catalog(self) -> AsyncIterator[dict]:
        cursor = None
        while True:
            params = {"closed": "false", "combo_status": "enabled", "limit": 100, "include_tag": "true"}
            if cursor:
                params["after_cursor"] = cursor
            page = await self._get(f"{GAMMA}/markets/keyset", params)
            for market in page.get("markets", []):
                yield market
            new = page.get("next_cursor")
            if not new or new == cursor or not page.get("markets"):
                return
            cursor = new

    async def markets_by_legs(self, leg_ids: list[str]) -> list[dict]:
        found = []
        for closed in ("false", "true"):
            params = [("closed", closed), ("include_tag", "true"), *(("position_ids", x) for x in leg_ids)]
            found += (await self._get(f"{GAMMA}/markets/keyset", params)).get("markets", [])
        return found

    async def books(self, tokens: list[str]) -> list[dict]:
        out = []
        for i in range(0, len(tokens), 100):
            body = [{"token_id": t} for t in tokens[i : i + 100]]
            out += await self._retried(lambda body=body: self.http.post(f"{CLOB}/books", json=body))
        return out

    async def event_by_slug(self, slug: str) -> list[dict]:
        """All markets of one event, each carrying the event and its tags."""
        out = []
        for event in await self._get(f"{GAMMA}/events", {"slug": slug}):
            mine = {k: event[k] for k in ("id", "slug", "gameId") if k in event}
            out += [{**m, "events": [mine], "tags": event.get("tags") or []} for m in event.get("markets") or []]
        return out

    async def price_history(self, token: str, start_s: int, end_s: int, bucket_s: int) -> list[dict]:
        """Past prices. One-minute prices are kept for about a week, 30-minute ones for about 90 days."""
        params = {"tokenId": token, "start": start_s, "end": end_s, "bucketSeconds": bucket_s}
        return complete_periods((await self._get(f"{DATA}/v2/prices-history", params)).get("data") or [])

    async def resolutions(self, conditions: list[str]) -> list[dict]:
        out = []
        for i in range(0, len(conditions), 20):
            params = {"condition": ",".join(conditions[i : i + 20])}
            out += (await self._get(f"{DATA}/v2/resolutions", params)).get("data", [])
        return out


class BookStream:
    """Follows order books for a growing set of tokens on one public WebSocket."""

    def __init__(self, on_message: Callable[[dict], None], on_alive: Callable[[set[str]], None],
                 stable_after_s: float = 60, batch_s: float = 1):
        self.batch_s = batch_s  # new tokens are collected this long, because the server limits messages
        self.stable_after_s = stable_after_s  # a connection this old resets the reconnect delay
        self.on_message, self.on_alive = on_message, on_alive
        self.wanted: set[str] = set()
        self._new = asyncio.Event()

    def add(self, tokens: set[str]) -> None:
        if not tokens <= self.wanted:
            self.wanted |= tokens
            self._new.set()

    def remove(self, tokens: set[str]) -> None:
        if tokens & self.wanted:
            self.wanted -= tokens
            self._new.set()

    async def run(self) -> None:
        attempt = 0
        while True:
            if not self.wanted:
                await self._new.wait()
            started = time.monotonic()
            try:
                async with (
                    connect(BOOK_WS, max_size=None, ping_interval=None, close_timeout=1) as ws,
                    asyncio.TaskGroup() as group,
                ):
                    sent: set[str] = set()
                    group.create_task(self._subscribe(ws, sent))
                    group.create_task(self._ping(ws))
                    group.create_task(self._read(ws, sent))
            except* RecorderFailed:
                raise
            except* (WebSocketException, OSError, TimeoutError) as errors:
                log.warning("book stream disconnected: %r", errors.exceptions[0])
            stable = time.monotonic() - started >= self.stable_after_s
            attempt = 0 if stable else min(attempt + 1, 5)
            await asyncio.sleep(backoff_s(attempt))

    async def _subscribe(self, ws, sent: set[str]) -> None:
        while True:
            self._new.clear()
            missing = sorted(self.wanted - sent)
            for i in range(0, len(missing), TOKENS_PER_SUBSCRIBE):
                group = missing[i : i + TOKENS_PER_SUBSCRIBE]
                kind = {"operation": "subscribe"} if sent else {"type": "market"}
                sent.update(group)
                await ws.send(json.dumps({"assets_ids": group, "initial_dump": True} | kind))
            if extra := sent - self.wanted:
                sent -= extra
                await ws.send(json.dumps({"assets_ids": sorted(extra), "operation": "unsubscribe"}))
            await asyncio.sleep(self.batch_s)
            await self._new.wait()

    async def _ping(self, ws) -> None:
        while True:
            await asyncio.sleep(10)
            await ws.send("PING")

    async def _read(self, ws, sent: set[str]) -> None:
        """A book can be trusted only once this connection has sent all of it. Changes were missed before that."""
        complete: set[str] = set()
        while True:
            async with asyncio.timeout(30):
                text = await ws.recv()
            if text == "PONG":
                complete &= sent
                self.on_alive(set(complete))
                continue
            try:
                data = json.loads(text)
            except ValueError:
                continue
            for message in data if isinstance(data, list) else [data]:
                if "bids" in message:
                    complete.add(message["asset_id"])
                elif changes := message.get("price_changes"):
                    message["price_changes"] = [c for c in changes if c["asset_id"] in complete]
                self.on_message(message)
