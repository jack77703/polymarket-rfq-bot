"""Recording every trade with its request, next to a random sample of all requests."""

import asyncio
import json

import httpx
import pytest

from rfqbot.config import DEFAULT
from rfqbot.recorder import HOLD_MS, OPEN_RFQ_MS, UNUSED_MS, Recorder
from rfqbot.sources.generator import MockWorld
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.sources.rfq_ws import RecorderFailed
from rfqbot.store.events import EventStore
from rfqbot.types import LegPrice, MarketInfo, MarketTrade, RfqReceived

T = 1_000_000


class Clock:
    ms = T

    def __call__(self):
        return self.ms


class FakeStream:
    def __init__(self):
        self.wanted = set()

    def add(self, tokens):
        self.wanted |= tokens

    def remove(self, tokens):
        self.wanted -= tokens


class Setup:
    def __init__(self, path):
        self.world, self.clock, self.stream = MockWorld(seed=1, games=2), Clock(), FakeStream()
        self.store = EventStore(path, NORMALIZERS)
        self.recorder = Recorder(self.store, self.world, "mock", now_ms=self.clock, stream=self.stream,
                                 share=0.0, keep_trades=True)
        self.legs = self.world.leg_ids(game=0)[:2]

    def send(self, kind, rfq="r1", legs=None, at=T):
        self.clock.ms = at
        self.recorder.on_rfq(json.dumps({
            "type": kind, "rfq_id": rfq, "condition_id": "0xc", "leg_position_ids": legs or self.legs,
            "direction": "BUY", "requested_size": {"unit": "notional", "value_e6": "5000000"},
            "submission_deadline": at + 400, "price_e6": "500000", "size_e6": "1000000", "executed_at": at}), at, "c")

    def book(self, leg, bid, at):
        self.clock.ms = at
        self.recorder.on_book_message({"asset_id": self.world.token(leg), "bids": [{"price": bid, "size": "900"}],
                                       "asks": [{"price": "0.99", "size": "900"}]})

    def events(self, *kinds):
        return [e for e in self.store.stream() if isinstance(e, kinds or object)]


@pytest.fixture
async def s(tmp_path):
    setup = Setup(tmp_path / "e.db")
    await setup.recorder.load_catalog()
    for leg in setup.world.leg_ids(game=0):
        setup.book(leg, "0.40", T - 1_000)
    yield setup
    setup.store.close()


async def test_a_traded_request_is_saved_with_its_own_time_and_the_prices_known_then(s):
    s.send("RFQ_REQUEST")
    s.book(s.legs[0], "0.70", T + OPEN_RFQ_MS + 5_000)  # after the request closed, so it must not be used for it
    s.send("RFQ_TRADE", at=T + 18_000)
    assert s.events() == []
    s.recorder.flush(T + 18_000 + HOLD_MS)
    kinds = [type(e) for e in s.events()]
    assert kinds.index(LegPrice) < kinds.index(RfqReceived) < kinds.index(MarketTrade)
    (rfq,), (trade,) = s.events(RfqReceived), s.events(MarketTrade)
    assert (rfq.recv_ms, trade.recv_ms) == (T, T + 18_000)
    before = [e for e in s.events(LegPrice) if e.seq < rfq.seq]
    assert set(s.legs) <= {e.leg_id for e in before}
    assert {(e.bid_e6, e.recv_ms, e.confirmed_ms) for e in before} == {(400_000, T, T - 1_000)}
    assert {e.leg_id for e in s.events(MarketInfo)} >= set(s.legs)


async def test_an_untraded_request_outside_the_sample_is_dropped(s):
    s.send("RFQ_REQUEST")
    s.book(s.legs[0], "0.41", T + 100)
    s.recorder.flush(T + 2 * HOLD_MS)
    assert s.events() == []
    assert not s.recorder.waiting and not s.recorder.requests  # nothing left in memory


async def test_price_moves_while_a_traded_request_was_open_are_saved(s):
    s.send("RFQ_REQUEST")
    s.book(s.legs[0], "0.45", T + 200)
    s.send("RFQ_TRADE", at=T + 9_000)
    s.recorder.flush(T + 9_000 + HOLD_MS)
    (rfq,) = s.events(RfqReceived)
    assert [(e.bid_e6, e.recv_ms) for e in s.events(LegPrice) if e.seq > rfq.seq][:1] == [(450_000, T + 200)]


async def test_requests_kept_for_their_trade_are_marked(s):
    s.send("RFQ_REQUEST")
    s.send("RFQ_TRADE", at=T + 1_000)
    s.recorder.share = 1.0
    s.send("RFQ_REQUEST", rfq="sampled", at=T + 2_000)
    s.recorder.flush(T + 2_000 + HOLD_MS)
    assert {e.rfq_id for e in s.events(RfqReceived)} == {"r1", "sampled"}
    assert s.store.trade_only_ids("mock") == {"r1"}


async def test_everything_is_written_in_the_order_it_arrived(s):
    for i in range(6):
        s.send("RFQ_REQUEST", rfq=f"r{i}", at=T + i * 10)
    for i in (4, 1, 3):
        s.send("RFQ_TRADE", rfq=f"r{i}", at=T + 5_000 - i)
    s.recorder.on_gap(1, 2)
    s.recorder.flush(T + 5_000 + HOLD_MS)
    assert [e.rfq_id for e in s.events(RfqReceived)] == ["r1", "r3", "r4"]
    seqs = [(e.seq, e.recv_ms) for e in s.events()]
    assert seqs == sorted(seqs)


async def test_a_trade_whose_request_we_never_saw_is_still_saved(s):
    s.send("RFQ_TRADE", rfq="unknown")
    s.recorder.flush(T + HOLD_MS)
    assert [e.rfq_id for e in s.events(MarketTrade)] == ["unknown"]


async def test_stopping_saves_what_is_waiting(s):
    s.send("RFQ_REQUEST")
    s.send("RFQ_TRADE", at=T + 1_000)
    s.send("RFQ_REQUEST", rfq="no trade yet", at=T + 1_500)
    s.recorder.flush()
    assert [e.rfq_id for e in s.events(RfqReceived)] == ["r1"]


async def test_prices_are_followed_before_a_game_and_dropped_once_it_starts(s):
    s.send("RFQ_REQUEST")
    tokens = {s.world.token(x) for x in s.legs}
    assert tokens <= s.stream.wanted
    start = s.recorder.info[s.legs[0]].start_ms
    s.clock.ms = start
    s.recorder.drop_unneeded()
    assert not tokens & s.stream.wanted
    s.send("RFQ_REQUEST", rfq="in play", at=start + 1)
    assert not tokens & s.stream.wanted


async def test_prices_of_saved_legs_are_still_polled_during_the_game(s):
    s.send("RFQ_REQUEST")
    s.send("RFQ_TRADE", at=T + 1_000)
    s.recorder.flush(T + 1_000 + HOLD_MS)
    start = s.recorder.info[s.legs[0]].start_ms
    s.clock.ms = start + 60_000
    s.recorder.drop_unneeded()
    await s.recorder.poll_unfollowed()
    s.recorder.flush(start + 60_000 + HOLD_MS)
    assert {e.leg_id for e in s.events(LegPrice) if e.recv_ms == start + 60_000} >= set(s.legs)


async def test_a_failed_write_is_not_skipped(s, monkeypatch):
    """Otherwise the message is lost, while later ones are saved and hide the gap."""
    s.send("RFQ_TRADE", rfq="a")
    s.send("RFQ_TRADE", rfq="b", at=T + 1)
    good = s.store.record
    monkeypatch.setattr(s.store, "record", lambda *a: (_ for _ in ()).throw(OSError("locked")))
    with pytest.raises(RecorderFailed):
        s.recorder.flush()
    monkeypatch.setattr(s.store, "record", good)
    s.recorder.flush()
    assert [e.rfq_id for e in s.events(MarketTrade)] == ["a", "b"]


async def test_nothing_is_saved_after_a_failed_write(s, monkeypatch):
    class Feed:
        async def run(self):
            s.send("RFQ_TRADE", rfq="a")
            s.recorder.flush()

    def fail(*args):
        monkeypatch.undo()  # the disk works again right after
        raise OSError("disk full")

    monkeypatch.setattr(s.store, "record", fail)

    s.stream.run = lambda: asyncio.sleep(60)
    with pytest.raises(RecorderFailed):
        await s.recorder.run(Feed())
    assert s.events(MarketTrade) == []


async def test_a_trade_at_the_last_moment_the_engine_accepts_keeps_its_request(s):
    last = 400 + DEFAULT.accept_window_ms + DEFAULT.expiry_grace_ms
    s.send("RFQ_REQUEST")
    s.recorder.flush(T + last)
    s.send("RFQ_TRADE", at=T + last)
    s.recorder.flush()
    assert len(s.events(RfqReceived)) == 1


async def test_a_trade_with_a_broken_id_does_not_stop_the_recorder(s):
    s.send("RFQ_TRADE", rfq=["not", "text"])
    s.recorder.flush()
    (row,) = s.store.db.execute("SELECT payload FROM raw_messages").fetchall()
    assert "not" in row[0]


async def test_markets_missing_from_the_catalog_are_fetched_for_every_request(tmp_path):
    s = Setup(tmp_path / "e.db")  # catalog never loaded
    s.send("RFQ_REQUEST")
    await s.recorder.fetch_missing()
    assert {s.world.token(x) for x in s.legs} <= s.stream.wanted
    s.world.offline = True
    s.send("RFQ_REQUEST", rfq="r2", legs=["made up", *s.legs])
    with pytest.raises(httpx.HTTPError):
        await s.recorder.fetch_missing()
    s.store.close()


async def test_markets_nobody_asks_about_anymore_are_dropped(s):
    s.send("RFQ_REQUEST")
    s.clock.ms = T + UNUSED_MS
    s.recorder.drop_unneeded()
    assert s.stream.wanted
    s.clock.ms = T + UNUSED_MS + OPEN_RFQ_MS + 1
    s.recorder.drop_unneeded()
    assert not s.stream.wanted


async def test_prices_already_polled_survive_a_later_failure(s, monkeypatch):
    s.send("RFQ_REQUEST")
    s.send("RFQ_REQUEST", rfq="r2", legs=s.world.leg_ids(game=1)[:2])
    s.send("RFQ_TRADE", at=T + 1_000)
    s.send("RFQ_TRADE", rfq="r2", at=T + 1_000)
    s.recorder.flush()
    s.stream.wanted.clear()
    monkeypatch.setattr("rfqbot.recorder.BOOKS_PER_CALL", 1)
    good, calls = s.world.books, []

    async def fail_second(tokens):
        calls.append(tokens)
        if len(calls) == 2:
            raise httpx.ReadTimeout("slow")
        return await good(tokens)

    s.world.books = fail_second
    s.clock.ms = T + 50_000
    with pytest.raises(httpx.HTTPError):
        await s.recorder.poll_unfollowed()
    s.recorder.flush()
    assert len([e for e in s.events(LegPrice) if e.recv_ms == T + 50_000]) == 1


@pytest.mark.parametrize("first", [True, False])
def test_one_file_cannot_mix_both_ways_of_recording(tmp_path, first):
    """Rates compare all trades with the whole feed."""
    store, world = EventStore(tmp_path / "e.db", NORMALIZERS), MockWorld(seed=1)
    Recorder(store, world, "live", keep_trades=first)._record("rfq_traded" if first else "rfq_ws", {"type": "x"}, T)
    Recorder(store, world, "live", keep_trades=first)
    with pytest.raises(RecorderFailed, match="new file"):
        Recorder(store, world, "live", keep_trades=not first)
    Recorder(store, world, "mock", keep_trades=not first)  # another source has its own rates
    store.close()


async def test_one_rejected_leg_does_not_block_the_lookup_of_others(tmp_path):
    s = Setup(tmp_path / "e.db")
    good = s.world.markets_by_legs

    async def picky(legs):
        if "!bad" in legs:
            reply = httpx.Response(422, request=httpx.Request("GET", "http://x"))
            raise httpx.HTTPStatusError("bad", request=reply.request, response=reply)
        return await good(legs)

    s.world.markets_by_legs = picky
    s.send("RFQ_REQUEST", legs=["!bad", *s.legs])
    for _ in range(4):
        await s.recorder.fetch_missing()
    assert {s.world.token(x) for x in s.legs} <= s.stream.wanted and not s.recorder.missing
    s.store.close()


async def test_a_newly_found_market_is_not_dropped_again_at_once(tmp_path):
    s = Setup(tmp_path / "e.db")
    now = s.world.infos[0].start_ms - 3_600_000
    s.send("RFQ_REQUEST", at=now)
    await s.recorder.fetch_missing()
    s.clock.ms = now + 60_000
    s.recorder.drop_unneeded()
    assert {s.world.token(x) for x in s.legs} <= s.stream.wanted
    s.store.close()


async def test_an_odd_message_neither_stops_recording_nor_loses_what_waits(s):
    s.send("RFQ_TRADE", rfq="a")
    s.recorder.on_rfq('{"type": ["odd"]}', T, "c")

    class Feed:
        async def run(self):
            raise RecorderFailed("something else broke, the database is fine")

    s.stream.run = lambda: asyncio.sleep(60)
    with pytest.raises(RecorderFailed):
        await s.recorder.run(Feed())
    assert [e.rfq_id for e in s.events(MarketTrade)] == ["a"]


async def test_a_sampled_request_is_followed_even_when_its_prices_are_fresh(s):
    s.recorder.share = 1.0
    s.send("RFQ_REQUEST")
    assert {s.world.token(x) for x in s.legs} <= s.stream.wanted


async def test_winner_markets_of_sampled_requests_stay_followed(s):
    """Pricing needs the winner market of a game even when the request does not name it."""
    s.recorder.share = 1.0
    winners = set(s.recorder.winners[s.recorder.info[s.legs[0]].event_id])
    leg = next(x for x in s.world.leg_ids(game=0) if x not in winners)
    now = s.recorder.info[leg].start_ms - 3_600_000
    s.send("RFQ_REQUEST", legs=[leg], at=now)
    s.clock.ms = now + 60_000
    s.recorder.drop_unneeded()
    assert {s.world.token(x) for x in (leg, *winners)} <= s.stream.wanted
