"""Always-on recorder: the only process that writes events.db."""

import asyncio
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable

import httpx

from rfqbot.market_data.books import BookCache
from rfqbot.market_data.metadata import parse_gamma_market
from rfqbot.market_data.settlements import resolved_payouts
from rfqbot.sources.rfq_ws import RecorderFailed, RfqFeed, wall_ms
from rfqbot.store.events import EventStore
from rfqbot.types import MarketInfo

log = logging.getLogger(__name__)

MARKET_FIELDS = (
    "id", "conditionId", "question", "slug", "outcomes", "positionIds", "clobTokenIds", "line",
    "sportsMarketType", "groupItemTitle", "gameStartTime", "negRisk", "comboStatus", "closed", "endDate",
)
OPEN_RFQ_MS = 11_000  # a quote can still matter for the 10 s acceptance window plus 1 s last look
VOLUME_EVERY_MS = 60_000
QUIET_PRICE_EVERY_MS = 60_000  # outside open RFQs, prices are only needed to value positions


class Recorder:
    def __init__(self, store: EventStore, client, source: str, now_ms: Callable[[], int] = wall_ms, stream=None,
                 share: float = 1.0):
        """share is the part of all combos to record. The live feed sends about 300 requests a second."""
        self.share, self.volume, self.volume_start = share, Counter(), None
        self.store, self.client, self.source, self.now_ms, self.stream = store, client, source, now_ms, stream
        self.books = BookCache()
        self.info: dict[str, MarketInfo] = {}
        self.market: dict[str, dict] = {}
        self.legs_of_token: dict[str, str] = {}
        self.winners: dict[str, set[str]] = {}  # game to the legs of its winner market
        self.open_until: dict[str, int] = {}
        self.last_saved: dict[str, int] = {}
        self.saved_market: dict[str, str] = {}
        self.unsettled: dict[str, set[str]] = {}  # condition ID to leg IDs
        self.tasks: set[asyncio.Task] = set()
        self._resume()

    def _resume(self) -> None:
        """After a restart, keep following every leg that has not settled."""
        rows = self.store.db.execute(
            "SELECT DISTINCT m.market_id, m.leg_id FROM markets m JOIN rfq_legs l ON l.leg_id = m.leg_id "
            "WHERE m.leg_id NOT IN (SELECT leg_id FROM settlements)"
        )
        for condition, leg in rows:
            self.unsettled.setdefault(condition, set()).add(leg)

    # Saving

    def _save(self, kind: str, body, recv_ms: int | None = None, conn_id: str = "") -> None:
        payload = body if isinstance(body, str) else json.dumps(body)
        try:
            self.store.record(self.source, kind, payload, recv_ms or self.now_ms(), conn_id)
        except Exception as exc:
            raise RecorderFailed(f"could not save {kind}: {exc}") from exc

    def on_gap(self, start_ms: int, end_ms: int | None) -> None:
        self._save("gap", {"start_ms": start_ms, "end_ms": end_ms})

    def _is_sampled(self, payload: str, recv_ms: int) -> bool:
        """Count every message, then pick combos by hash, so a combo is recorded in full or not at all."""
        try:
            message = json.loads(payload)
            kind, combo = message["type"], message.get("condition_id")
        except (ValueError, KeyError, TypeError, AttributeError):
            return True  # malformed, so keep it for inspection
        self.volume_start = self.volume_start or recv_ms
        if recv_ms - self.volume_start >= VOLUME_EVERY_MS:
            self._save("feed_volume", {"start_ms": self.volume_start, "end_ms": recv_ms, "share": self.share,
                                       "requests": self.volume["RFQ_REQUEST"], "trades": self.volume["RFQ_TRADE"]})
            self.volume, self.volume_start = Counter(), recv_ms
        self.volume[kind] += 1
        if self.share >= 1 or not isinstance(combo, str):
            return True
        return int.from_bytes(hashlib.sha256(combo.encode()).digest()[:8]) < self.share * 2**64

    def on_rfq(self, payload: str, recv_ms: int, conn_id: str) -> None:
        if not self._is_sampled(payload, recv_ms):
            return
        legs = self._request_legs(payload)
        ready = [leg for leg in self._with_siblings(legs) if self._is_fresh(leg, recv_ms)]
        for leg in ready:
            self._save_leg(leg)
        self._save("rfq_ws", payload, recv_ms, conn_id)
        if not legs:
            return
        for leg in legs:
            self.open_until[leg] = recv_ms + OPEN_RFQ_MS
        if not set(legs) <= set(ready):
            self._spawn(self._complete(legs))

    @staticmethod
    def _request_legs(payload: str) -> list[str]:
        try:
            message = json.loads(payload)
            legs = message["leg_position_ids"] if message["type"] == "RFQ_REQUEST" else []
            return [x for x in legs if isinstance(x, str)] if isinstance(legs, list) else []
        except (ValueError, KeyError, TypeError):
            return []

    def _is_fresh(self, leg: str, now: int) -> bool:
        info = self.info.get(leg)
        book = info and self.books.snapshot(info.token_id)
        return bool(book) and now - book["confirmed_ms"] <= 30_000

    def _with_siblings(self, legs: list[str]) -> list[str]:
        """Add each game's winner market. Pricing needs it to know who the favorite is."""
        out = dict.fromkeys(legs)
        for leg in legs:
            info = self.info.get(leg)
            if info:
                out.update(dict.fromkeys(sorted(self.winners.get(info.event_id, ()))))
        return list(out)

    def _save_leg(self, leg: str) -> None:
        info = self.info[leg]
        market = json.dumps(self.market[info.market_id], sort_keys=True)
        if self.saved_market.get(info.market_id) != market:
            self._save("gamma_market", market)
            self.saved_market[info.market_id] = market
        self.unsettled.setdefault(info.market_id, set()).add(leg)
        self._save_price(leg)

    def _save_price(self, leg: str) -> None:
        self._save("leg_price", {"leg_id": leg, **self.books.snapshot(self.info[leg].token_id), "kind": "book"})
        self.last_saved[leg] = self.now_ms()

    # Market data

    def learn(self, market: dict) -> None:
        kept = {k: market[k] for k in MARKET_FIELDS if k in market}
        event = (market.get("events") or [{}])[0]
        kept["events"] = [{k: event[k] for k in ("id", "slug", "title", "gameId") if k in event}]
        kept["tags"] = [{"slug": t["slug"]} for t in market.get("tags") or []]
        try:
            infos = parse_gamma_market(kept, 0, 0, self.source)
        except (KeyError, ValueError, TypeError) as exc:
            log.warning("skipped market %s: %s", market.get("id"), exc)
            return
        self.market[market["conditionId"]] = kept
        for info in infos:
            self.info[info.leg_id] = info
            self.legs_of_token[info.token_id] = info.leg_id
            if info.bet_type == "moneyline" and not info.negated and info.event_id.startswith("game:"):
                self.winners.setdefault(info.event_id, set()).add(info.leg_id)

    async def load_catalog(self) -> int:
        async for market in self.client.catalog():
            self.learn(market)
        return len(self.market)

    async def _complete(self, legs: list[str]) -> None:
        """Fetch whatever an RFQ needs that we do not have yet."""
        try:
            if unknown := [leg for leg in legs if leg not in self.info]:
                for market in await self.client.markets_by_legs(unknown):
                    self.learn(market)
            wanted = [leg for leg in self._with_siblings(legs) if leg in self.info]
            for book in await self.client.books([self.info[leg].token_id for leg in wanted]):
                self.books.apply(book, self.now_ms())
        except httpx.HTTPError as exc:
            log.warning("market data unavailable: %s", type(exc).__name__)
            return
        for leg in wanted:
            if self.books.snapshot(self.info[leg].token_id):
                self._save_leg(leg)
        if self.stream:
            self.stream.add({self.info[leg].token_id for leg in wanted})

    def on_book_message(self, message: dict) -> None:
        now = self.now_ms()
        for token in self.books.apply(message, now):
            leg = self.legs_of_token.get(token)
            if leg is None:
                continue
            is_open = now <= self.open_until.get(leg, 0)
            if is_open or now - self.last_saved.get(leg, 0) >= QUIET_PRICE_EVERY_MS:
                self._save_price(leg)

    async def poll_settlements(self) -> None:
        rows = await self.client.resolutions(sorted(self.unsettled))
        for condition, payouts in resolved_payouts(rows).items():
            for leg in sorted(self.unsettled.pop(condition, ())):
                index = self.info[leg].outcome_index if leg in self.info else int(leg) % 2
                self._save("settlement", {"leg_id": leg, "payout_e6": payouts[index]})

    # Running

    def _spawn(self, work) -> None:
        task = asyncio.create_task(work)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def drain(self) -> None:
        while self.tasks:
            await asyncio.gather(*self.tasks)

    async def _every(self, seconds: float, work: Callable) -> None:
        while True:
            try:
                await work()
            except httpx.HTTPError as exc:
                log.warning("%s failed, will retry: %s", work.__name__, type(exc).__name__)
            await asyncio.sleep(seconds)

    async def _watch_tasks(self) -> None:
        """A background save that fails must stop the recorder too."""
        while True:
            for task in list(self.tasks):
                if task.done():
                    task.result()
            if self.tasks:
                done, _ = await asyncio.wait(self.tasks, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            else:
                await asyncio.sleep(0.05)

    async def run(self, feed: RfqFeed, catalog_every_s: float = 600, settle_every_s: float = 60) -> None:
        jobs = [feed.run(), self._every(settle_every_s, self.poll_settlements), self._watch_tasks(),
                self._every(catalog_every_s, self.load_catalog)]
        if self.stream:
            jobs.append(self.stream.run())
        tasks = [asyncio.create_task(job) for job in jobs]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def run_mock(self, seconds: float) -> None:
        """Record from a local server that plays simulated RFQs, with one dropped connection."""
        from rfqbot.sources.mock_server import MockRfqServer
        from rfqbot.sources.rfq_ws import Credentials

        creds = Credentials("mock", "mock", "mock", "0x0", "0x0", 0)
        async with MockRfqServer(self.client.live_scripts(seconds)) as server:
            feed = RfqFeed(server.url, creds, self.on_rfq, self.on_gap, now_ms=self.now_ms, min_backoff_s=0.05,
                           down_since_ms=self.store.last_ms)
            try:
                async with asyncio.timeout(seconds):
                    await self.run(feed, settle_every_s=0.5)
            except TimeoutError:
                pass
        await self.drain()

    def summary(self) -> dict[str, int]:
        """Rows per table. Rows are only ever added, so the last row number is the count, without a slow scan."""
        tables = ("raw_messages", "rfqs", "rfq_legs", "market_trades", "leg_prices", "markets", "settlements",
                  "connection_gaps")
        return {t: self.store.db.execute(f"SELECT coalesce(max(rowid), 0) FROM {t}").fetchone()[0] for t in tables}
