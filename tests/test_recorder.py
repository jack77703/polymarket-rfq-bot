import asyncio
import json

import pytest

from rfqbot.recorder import Recorder
from rfqbot.sources.generator import MockWorld
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.sources.rfq_ws import RecorderFailed
from rfqbot.store.events import EventStore
from rfqbot.types import FeedGap, LegPrice, LegSettled, MarketInfo, RfqReceived


class Clock:
    ms = 1_000_000

    def __call__(self):
        return self.ms


@pytest.fixture
def world():
    return MockWorld(seed=1, games=2)


@pytest.fixture
def store(tmp_path):
    s = EventStore(tmp_path / "events.db", NORMALIZERS)
    yield s
    s.close()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def recorder(world, store, clock):
    return Recorder(store, world, "mock", now_ms=clock)


def request(world, rfq_id="r1", legs=None, deadline=1_000_400):
    return json.dumps({
        "type": "RFQ_REQUEST", "rfq_id": rfq_id, "leg_position_ids": legs or world.leg_ids(game=0)[:2],
        "condition_id": "0xc", "direction": "BUY", "side": "YES",
        "requested_size": {"unit": "notional", "value_e6": "5000000"}, "submission_deadline": deadline})


async def test_first_rfq_on_a_leg_records_market_and_price_for_every_leg(recorder, world, store):
    await recorder.load_catalog()
    recorder.on_rfq(request(world), 1_000_000, "c")
    await recorder.drain()
    events = list(store.stream())
    priced = {e.leg_id for e in events if isinstance(e, LegPrice)}
    assert set(world.leg_ids(game=0)[:2]) <= priced
    assert {e.leg_id for e in events if isinstance(e, MarketInfo)} >= priced


async def test_cached_prices_are_recorded_before_the_rfq(recorder, world, store):
    await recorder.load_catalog()
    recorder.on_rfq(request(world), 1_000_000, "c")
    await recorder.drain()
    last = max(e.seq for e in store.stream())
    recorder.on_rfq(request(world, "r2"), 1_000_100, "c")
    kinds = [type(e) for e in store.stream(after_seq=last)]
    assert kinds[-1] is RfqReceived and kinds.count(LegPrice) >= 2


async def test_three_way_siblings_are_priced_too(recorder, world, store):
    await recorder.load_catalog()
    draw = next(x.leg_id for x in world.infos if x.subject == "draw" and not x.negated)
    recorder.on_rfq(request(world, legs=[draw, world.leg_ids(game=1)[0]]), 1_000_000, "c")
    await recorder.drain()
    event = next(x.event_id for x in world.infos if x.leg_id == draw)
    yes = {x.leg_id for x in world.infos
           if x.event_id == event and x.bet_type == "moneyline" and not x.negated}
    assert yes <= {e.leg_id for e in store.stream() if isinstance(e, LegPrice)} and len(yes) == 3


async def test_leg_missing_from_catalog_is_fetched(recorder, world, store):
    recorder.on_rfq(request(world), 1_000_000, "c")  # catalog never loaded
    await recorder.drain()
    assert any(isinstance(e, MarketInfo) for e in store.stream())


async def test_rfq_is_saved_even_when_market_data_is_down(recorder, world, store):
    world.offline = True
    recorder.on_rfq(request(world), 1_000_000, "c")
    await recorder.drain()
    assert [type(e) for e in store.stream()] == [RfqReceived]


async def test_settlement_time_is_when_we_learned_it(recorder, world, store, clock):
    await recorder.load_catalog()
    recorder.on_rfq(request(world), 1_000_000, "c")
    await recorder.drain()
    await recorder.poll_settlements()
    assert not any(isinstance(e, LegSettled) for e in store.stream())
    world.finish_all_games()
    clock.ms = 9_000_000
    await recorder.poll_settlements()
    await recorder.poll_settlements()
    settled = [e for e in store.stream() if isinstance(e, LegSettled)]
    assert set(world.leg_ids(game=0)[:2]) <= {e.leg_id for e in settled}
    assert {e.recv_ms for e in settled} == {9_000_000}
    assert len({e.leg_id for e in settled}) == len(settled)


async def test_price_changes_are_recorded_while_an_rfq_is_open(recorder, world, store, clock):
    await recorder.load_catalog()
    recorder.on_rfq(request(world), 1_000_000, "c")
    await recorder.drain()
    leg = world.leg_ids(game=0)[0]
    last = max(e.seq for e in store.stream())
    clock.ms = 1_000_200
    for price in ("0.01", "0.02"):
        recorder.on_book_message({"event_type": "book", "asset_id": world.token(leg),
                                  "bids": [{"price": price, "size": "5"}], "asks": [{"price": "0.99", "size": "5"}]})
    assert [e.bid_e6 for e in store.stream(after_seq=last)] == [10_000, 20_000]


async def test_gap_is_recorded(recorder, store):
    recorder.on_gap(5, None)
    recorder.on_gap(5, 9)
    assert [(e.start_ms, e.end_ms) for e in store.stream() if isinstance(e, FeedGap)] == [(5, None), (5, 9)]


async def test_store_failure_stops_the_recorder(recorder, world, store):
    await recorder.load_catalog()
    store.db.execute("DROP TABLE raw_messages")
    with pytest.raises(RecorderFailed):
        await asyncio.wait_for(recorder.run_mock(seconds=2), 5)


async def test_mock_run_produces_a_complete_dataset(recorder, world, store):
    recorder.now_ms = __import__("rfqbot.sources.rfq_ws", fromlist=["wall_ms"]).wall_ms
    await asyncio.wait_for(recorder.run_mock(seconds=1.5), 10)
    counts = recorder.summary()
    assert counts["rfqs"] > 3 and counts["market_trades"] > 0 and counts["leg_prices"] > 0
    assert counts["connection_gaps"] >= 2


def feed_message(kind, rfq, combo):
    return json.dumps({"type": kind, "rfq_id": rfq, "condition_id": combo, "leg_position_ids": ["1", "2"],
                       "direction": "BUY", "requested_size": {"unit": "notional", "value_e6": "5000000"},
                       "submission_deadline": 1_000_400, "price_e6": "500000", "size_e6": "1000000",
                       "executed_at": 1_000_500})


def sampled(world, store, clock, share, minutes=0):
    recorder = Recorder(store, world, "mock", now_ms=clock, share=share)
    for i in range(400):
        recorder._spawn = lambda work: work.close()
        recorder.on_rfq(feed_message("RFQ_REQUEST", f"r{i}", f"0x{i % 200}"), 1_000_000, "c")
        recorder.on_rfq(feed_message("RFQ_TRADE", f"r{i}", f"0x{i % 200}"), 1_000_001, "c")
    recorder.on_rfq('{"type": "RFQ_UNMET_DEMAND_SUMMARY"}', 1_000_000 + minutes * 60_000, "c")
    return [json.loads(p) for (p,) in store.db.execute("SELECT payload FROM raw_messages WHERE kind = 'rfq_ws'")]


def test_sampling_keeps_every_message_of_the_chosen_combos(world, store, clock):
    saved = sampled(world, store, clock, share=0.25)
    requests = {m["rfq_id"]: m["condition_id"] for m in saved if m["type"] == "RFQ_REQUEST"}
    assert {m["rfq_id"] for m in saved if m["type"] == "RFQ_TRADE"} == set(requests)
    chosen = set(requests.values())
    assert 25 <= len(chosen) <= 75 and len(requests) == 2 * len(chosen)
    assert saved[-1]["type"] == "RFQ_UNMET_DEMAND_SUMMARY"  # messages about the whole feed are always kept


def test_the_number_of_skipped_requests_is_recorded(world, store, clock):
    sampled(world, store, clock, share=0.25, minutes=1)
    (volume,) = store.db.execute("SELECT payload FROM raw_messages WHERE kind = 'feed_volume'").fetchone()
    assert json.loads(volume) == {"start_ms": 1_000_000, "end_ms": 1_060_000, "share": 0.25,
                                  "requests": 400, "trades": 400, "keep_trades": False}


def test_without_sampling_everything_is_saved(world, store, clock):
    assert len(sampled(world, store, clock, share=1.0)) == 801


async def test_summary_stays_fast_by_never_scanning_a_table(recorder, world, store):
    """The live log prints these counts every minute. A scan blocks the recorder for longer as the file grows."""
    await recorder.load_catalog()
    recorder.on_rfq(request(world), 1_000_000, "c")
    recorder.on_rfq(request(world), 1_000_001, "c")  # repeated, so only the raw row is added
    await recorder.drain()
    queries = []
    store.db.set_trace_callback(queries.append)
    counts = recorder.summary()
    store.db.set_trace_callback(None)
    assert counts == {t: store.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in counts}
    assert counts["rfqs"] == 1
    plans = [row[3] for q in queries for row in store.db.execute(f"EXPLAIN QUERY PLAN {q}")]
    assert plans and not [p for p in plans if p.startswith("SCAN")]
