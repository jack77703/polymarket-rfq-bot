"""Always-on recorder: the only process that writes events.db."""

import asyncio
import hashlib
import json
import logging
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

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
UNFOLLOWED_EVERY_S = 300
QUIET_PRICE_EVERY_MS = 60_000  # outside open RFQs, prices are only needed to value positions
HOLD_MS = 135_000  # longer than the engine waits for a trade, which is 131 s after the request's deadline
UNUSED_MS = 2 * 3_600_000  # stop following a market nobody has asked about for this long
BOOKS_PER_CALL, SETTLEMENTS_PER_CALL, MARKETS_PER_CALL = 100, 20, 25


@dataclass(slots=True)
class Waiting:
    """Something received but not written yet. It keeps the time it arrived."""
    recv_ms: int
    kind: str
    body: object
    conn_id: str = ""
    legs: tuple = ()  # (leg, market, price) for every leg of a request, as known when it arrived
    request: str | None = None  # write only if this request traded
    open_leg: str | None = None  # write only if a traded request on this leg was open


class Recorder:
    def __init__(self, store: EventStore, client, source: str, now_ms: Callable[[], int] = wall_ms, stream=None,
                 share: float = 1.0, keep_trades: bool = False):
        """share is the part of all combos to record. The live feed sends about 300 requests a second.

        keep_trades also records every trade on the feed with its request. Nobody knows which requests will trade,
        so everything waits HOLD_MS before it is written, in the order it arrived.
        """
        self.keep_trades = keep_trades
        self.write_failed = False
        self.waiting: deque[Waiting] = deque()
        self.requests: dict[str, tuple[int, list[str]]] = {}  # waiting requests outside the sample
        self.missing: set[str] = set()  # legs we know nothing about
        self.looked_up: set[str] = set()
        self.traded: dict[str, int] = {}  # those of them that traded, and when
        self.traded_open: dict[str, list[tuple[int, int]]] = defaultdict(list)  # leg to when they were open
        self.share, self.volume, self.volume_start = share, Counter(), None
        self.store, self.client, self.source, self.now_ms, self.stream = store, client, source, now_ms, stream
        self.books = BookCache()
        self.info: dict[str, MarketInfo] = {}
        self.market: dict[str, dict] = {}
        self.legs_of_token: dict[str, str] = {}
        self.winners: dict[str, set[str]] = {}  # game to the legs of its winner market
        self.open_until: dict[str, int] = {}
        self.maybe_open_until: dict[str, int] = {}  # the same for requests outside the sample
        self.last_asked: dict[str, int] = {}  # when a request last needed this leg
        self.last_saved: dict[str, int] = {}
        self.saved_market: dict[str, str] = {}
        self.unsettled: dict[str, set[str]] = {}  # condition ID to leg IDs
        self.tasks: set[asyncio.Task] = set()
        self._check_file()
        self._resume()

    def _check_file(self) -> None:
        """Rates compare every trade with the whole feed, so one file cannot mix both ways of recording."""
        def has(kind: str) -> bool:
            sql = "SELECT 1 FROM raw_messages WHERE kind = ? AND source = ? LIMIT 1"
            return self.store.db.execute(sql, (kind, self.source)).fetchone() is not None

        kept_trades = has("rfq_traded")
        if (kept_trades or has("rfq_ws")) and kept_trades != self.keep_trades:
            raise RecorderFailed("this file was recorded with a different --keep-trades setting, so use a new file")

    def _resume(self) -> None:
        """After a restart, keep following every leg that has not settled."""
        rows = self.store.db.execute(
            "SELECT DISTINCT m.market_id, m.leg_id FROM markets m JOIN rfq_legs l ON l.leg_id = m.leg_id "
            "WHERE m.leg_id NOT IN (SELECT leg_id FROM settlements)"
        )
        for condition, leg in rows:
            self.unsettled.setdefault(condition, set()).add(leg)

    # Saving

    def _save(self, kind: str, body, recv_ms: int | None = None, conn_id: str = "", **rules) -> None:
        item = Waiting(recv_ms or self.now_ms(), kind, body, conn_id, **rules)
        if self.keep_trades:
            self.waiting.append(item)
        else:
            self._write(item)

    def _write(self, item: Waiting) -> None:
        for leg, market, price in item.legs:
            text = json.dumps(market, sort_keys=True)
            if self.saved_market.get(market["conditionId"]) != text:
                self._record("gamma_market", text, item.recv_ms)
                self.saved_market[market["conditionId"]] = text
            self.unsettled.setdefault(market["conditionId"], set()).add(leg)
            if price:
                self._record("leg_price", {"leg_id": leg, **price, "kind": "book"}, item.recv_ms)
                self.last_saved[leg] = max(item.recv_ms, self.last_saved.get(leg, 0))
        if item.kind != "legs":
            self._record(item.kind, item.body, item.recv_ms, item.conn_id)

    def _record(self, kind: str, body, recv_ms: int, conn_id: str = "") -> None:
        payload = body if isinstance(body, str) else json.dumps(body)
        try:
            self.store.record(self.source, kind, payload, recv_ms, conn_id)
        except Exception as exc:
            self.write_failed = True
            raise RecorderFailed(f"could not save {kind}: {exc}") from exc

    def flush(self, now: int | None = None) -> None:
        """Write what has waited long enough, or everything when no time is given."""
        while self.waiting and (now is None or self.waiting[0].recv_ms <= now - HOLD_MS):
            item = self.waiting[0]
            if self._is_wanted(item):
                self._write(item)
            self.waiting.popleft()  # only now, so a failed write is never skipped
            if item.request is not None:
                self.requests.pop(item.request, None)
        if now is not None:
            for rfq_id in [k for k, ms in self.traded.items() if ms <= now - 2 * HOLD_MS]:
                del self.traded[rfq_id]
            for leg in [k for k, times in self.traded_open.items() if times[-1][1] <= now - 2 * HOLD_MS]:
                del self.traded_open[leg]

    def _is_wanted(self, item: Waiting) -> bool:
        if item.request is not None:
            return item.request in self.traded
        if item.open_leg is not None:
            return any(start <= item.recv_ms <= end for start, end in self.traded_open.get(item.open_leg, ()))
        return True

    def on_gap(self, start_ms: int, end_ms: int | None) -> None:
        self._save("gap", {"start_ms": start_ms, "end_ms": end_ms})

    def _count(self, kind: str, recv_ms: int) -> None:
        self.volume_start = self.volume_start or recv_ms
        if recv_ms - self.volume_start >= VOLUME_EVERY_MS:
            self._save("feed_volume", {"start_ms": self.volume_start, "end_ms": recv_ms, "share": self.share,
                                       "requests": self.volume["RFQ_REQUEST"], "trades": self.volume["RFQ_TRADE"], "keep_trades": self.keep_trades})
            self.volume, self.volume_start = Counter(), recv_ms
        self.volume[kind] += 1

    def _is_sampled(self, combo) -> bool:
        """Combos are picked by hash, so a combo is in the sample in full or not at all."""
        if self.share >= 1 or not isinstance(combo, str):
            return True
        return int.from_bytes(hashlib.sha256(combo.encode()).digest()[:8]) < self.share * 2**64

    def on_rfq(self, payload: str, recv_ms: int, conn_id: str) -> None:
        try:
            message = json.loads(payload)
            kind, combo = message["type"], message.get("condition_id")
            if not isinstance(kind, str):
                raise TypeError("type is not text")
        except (ValueError, KeyError, TypeError, AttributeError):
            self._save("rfq_ws", payload, recv_ms, conn_id)  # malformed, so keep it for inspection
            return
        self._count(kind, recv_ms)
        sampled = self._is_sampled(combo)
        if not sampled and not self.keep_trades:
            return
        legs = self._request_legs(message)
        if not sampled:
            self._hold(message, payload, legs, recv_ms, conn_id)
            return
        needed = self._with_siblings(legs)
        self._follow([leg for leg in needed if leg in self.info], recv_ms)
        ready = [leg for leg in needed if self._is_fresh(leg, recv_ms)]
        self._save("rfq_ws", payload, recv_ms, conn_id, legs=tuple(self._known(leg) for leg in ready))
        if not legs:
            return
        for leg in legs:
            self.open_until[leg] = recv_ms + OPEN_RFQ_MS
        if not set(legs) <= set(ready):
            self._spawn(self._complete(legs))

    def _hold(self, message: dict, payload: str, legs: list[str], recv_ms: int, conn_id: str) -> None:
        """A message outside the sample. A request is written only if it trades, with the prices known right now."""
        rfq_id = message.get("rfq_id")
        if not isinstance(rfq_id, str):
            self._save("rfq_ws", payload, recv_ms, conn_id)  # malformed, so keep it for inspection
        elif message["type"] == "RFQ_TRADE":
            self.traded[rfq_id] = recv_ms
            if rfq_id in self.requests:
                start, watched = self.requests[rfq_id]
                for leg in watched:
                    self.traded_open[leg].append((start, start + OPEN_RFQ_MS))
            self._save("rfq_traded", payload, recv_ms, conn_id)
        elif legs and rfq_id not in self.requests:
            self.missing.update(x for x in legs if x not in self.info and x not in self.looked_up)
            watched = [leg for leg in self._with_siblings(legs) if leg in self.info]
            self.requests[rfq_id] = recv_ms, watched
            self._save("rfq_traded", payload, recv_ms, conn_id, legs=tuple(self._known(x) for x in watched),
                       request=rfq_id)
            for leg in watched:
                self.maybe_open_until[leg] = recv_ms + OPEN_RFQ_MS
            self._follow(watched, recv_ms)

    def _follow(self, legs: Iterable[str], now: int) -> None:
        """Keep prices up to date until the game starts. Later ones are too fast to quote on and very many."""
        legs = [x for x in legs if not self._has_started(x, now)]
        self.last_asked.update(dict.fromkeys(legs, now))
        if self.stream:
            self.stream.add({self.info[x].token_id for x in legs})

    def _has_started(self, leg: str, now: int) -> bool:
        start = self.info[leg].start_ms
        return start is not None and now >= start

    def _known(self, leg: str) -> tuple[str, dict, dict | None]:
        info = self.info[leg]
        return leg, self.market[info.market_id], self.books.snapshot(info.token_id)

    @staticmethod
    def _request_legs(message: dict) -> list[str]:
        legs = message.get("leg_position_ids") if message["type"] == "RFQ_REQUEST" else []
        return [x for x in legs if isinstance(x, str)] if isinstance(legs, list) else []

    def _is_fresh(self, leg: str, now: int) -> bool:
        info = self.info.get(leg)
        book = info and self.books.snapshot(info.token_id)
        return bool(book) and (now - book["confirmed_ms"] <= 30_000 or self._has_started(leg, now))

    def _with_siblings(self, legs: list[str]) -> list[str]:
        """Add each game's winner market. Pricing needs it to know who the favorite is."""
        out = dict.fromkeys(legs)
        for leg in legs:
            info = self.info.get(leg)
            if info:
                out.update(dict.fromkeys(sorted(self.winners.get(info.event_id, ()))))
        return list(out)

    def _save_leg(self, leg: str, **rules) -> None:
        self._save("legs", None, legs=(self._known(leg),), **rules)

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
        self._follow(wanted, self.now_ms())

    def on_book_message(self, message: dict) -> None:
        now = self.now_ms()
        for token in self.books.apply(message, now):
            leg = self.legs_of_token.get(token)
            if leg is None:
                continue
            is_open = now <= self.open_until.get(leg, 0)
            if is_open or leg in self.last_saved and now - self.last_saved[leg] >= QUIET_PRICE_EVERY_MS:
                self.last_saved[leg] = now
                self._save_leg(leg)
            elif now <= self.maybe_open_until.get(leg, 0):
                self._save_leg(leg, open_leg=leg)

    async def fetch_missing(self) -> None:
        """Look up markets that are newer than the catalog, once each."""
        legs = sorted(self.missing)[:MARKETS_PER_CALL]
        if not legs:
            return
        for leg in [None] if len(legs) == 1 else [None, *legs]:
            try:
                for market in await self.client.markets_by_legs(legs if leg is None else [leg]):
                    self.learn(market)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 or exc.response.status_code >= 500:
                    raise
                continue  # one ID was refused, so ask for them one at a time
            if leg is None:
                break
        self.missing.difference_update(legs)
        self.looked_up.update(legs)
        self._follow([x for x in legs if x in self.info], self.now_ms())

    def drop_unneeded(self) -> None:
        """Games under way send most of the price updates, and the bot never quotes on them."""
        if not self.stream:
            return
        now, drop = self.now_ms(), set()
        for token in self.stream.wanted:
            leg = self.legs_of_token.get(token)
            if leg and (self._has_started(leg, now) or now - self.last_asked.get(leg, 0) > UNUSED_MS):
                drop.add(token)
        self.stream.remove(drop)

    async def poll_unfollowed(self) -> None:
        """Saved legs the stream no longer follows. Their prices are only needed to value open positions."""
        legs = {self.info[x].token_id: x for group in self.unsettled.values() for x in group
                if x in self.info and self.info[x].token_id not in self.stream.wanted}
        tokens = sorted(legs)
        for i in range(0, len(tokens), BOOKS_PER_CALL):
            for book in await self.client.books(tokens[i : i + BOOKS_PER_CALL]):
                self.books.apply(book, self.now_ms())
                self._save_leg(legs[book["asset_id"]])

    async def poll_settlements(self) -> None:
        now, waiting = self.now_ms(), self.unsettled
        if self.keep_trades:  # thousands of markets, so leave out games that have not started
            waiting = [c for c, legs in waiting.items()
                       if any(x not in self.info or self.info[x].start_ms is None or self._has_started(x, now)
                              for x in legs)]
        waiting = sorted(waiting)
        for i in range(0, len(waiting), SETTLEMENTS_PER_CALL):
            rows = await self.client.resolutions(waiting[i : i + SETTLEMENTS_PER_CALL])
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
            jobs += [self.stream.run(), self._every(60, self._drop_unneeded), self._every(UNFOLLOWED_EVERY_S, self.poll_unfollowed)]
        if self.keep_trades:
            jobs += [self._flush_forever(), self._every(1, self.fetch_missing)]
        tasks = [asyncio.create_task(job) for job in jobs]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if not self.write_failed:  # after a failed write, stop there and leave a visible gap
                self.flush()

    async def _drop_unneeded(self) -> None:
        self.drop_unneeded()

    async def _flush_forever(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            self.flush(self.now_ms())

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
