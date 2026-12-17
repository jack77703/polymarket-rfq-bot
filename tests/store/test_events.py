import json
import sqlite3

import pytest

from rfqbot.store.events import EventStore
from rfqbot.types import LegSettled, MarketTrade, RfqReceived


def _settled(payload, seq, recv_ms, source):
    d = json.loads(payload)
    return [LegSettled(seq, recv_ms, source, d["leg"], d["payout"])]


def _rfq(payload, seq, recv_ms, source):
    d = json.loads(payload)
    return [RfqReceived(seq, recv_ms, source, d["id"], "0xc", ("1", "2"), "BUY", "notional", 5_000_000, 400)]


def _boom(payload, seq, recv_ms, source):
    raise ValueError("bad payload")


@pytest.fixture
def store(tmp_path):
    s = EventStore(tmp_path / "events.db", {"settle": _settled, "rfq": _rfq, "boom": _boom})
    yield s
    s.close()


def settle(store, leg, recv_ms, source="mock"):
    return store.record(source, "settle", json.dumps({"leg": leg, "payout": 1_000_000}), recv_ms)


def test_raw_payload_round_trips_byte_for_byte(store):
    payload = '{"b":1, "a":2}'
    seq = store.append_raw("mock", "other", payload, 10, "c1")
    assert store.db.execute("SELECT payload FROM raw_messages WHERE seq=?", (seq,)).fetchone()[0] == payload


@pytest.mark.parametrize("sql", ["UPDATE raw_messages SET payload='x'", "DELETE FROM raw_messages"])
def test_raw_messages_are_append_only(store, sql):
    store.append_raw("mock", "other", "{}", 10, "c1")
    with pytest.raises(sqlite3.IntegrityError):
        store.db.execute(sql)


def test_stream_is_ordered_by_recv_ms_then_seq(store):
    for leg, ms in (("a", 30), ("b", 10), ("c", 10)):
        settle(store, leg, ms)
    assert [e.leg_id for e in store.stream()] == ["b", "c", "a"]


def test_stream_until_ms_excludes_later_events(store):
    settle(store, "a", 10)
    settle(store, "b", 11)
    assert [e.leg_id for e in store.stream(until_ms=10)] == ["a"]


def test_stream_filters_by_source(store):
    settle(store, "a", 10, "mock")
    settle(store, "b", 11, "live")
    assert [e.leg_id for e in store.stream(sources=["live"])] == ["b"]


def test_stream_after_seq_returns_only_newer_records(store):
    first = settle(store, "a", 10)
    settle(store, "b", 11)
    assert [e.leg_id for e in store.stream(after_seq=first)] == ["b"]


def test_duplicate_rfq_keeps_both_raw_rows_but_one_event(store):
    store.record("mock", "rfq", '{"id":"r1"}', 10)
    store.record("mock", "rfq", '{"id":"r1"}', 20)
    assert store.db.execute("SELECT count(*) FROM raw_messages").fetchone()[0] == 2
    assert [e.recv_ms for e in store.stream()] == [10]
    assert store.db.execute("SELECT leg_index, leg_id FROM rfq_legs").fetchall() == [(0, "1"), (1, "2")]


def test_normalizer_failure_keeps_raw_message(store):
    store.record("mock", "boom", "{}", 10)
    assert store.db.execute("SELECT count(*) FROM raw_messages").fetchone()[0] == 1
    assert list(store.stream()) == []


def test_rebuild_normalized_reproduces_identical_events(store):
    store.record("mock", "rfq", '{"id":"r1"}', 10)
    settle(store, "a", 12)
    before = list(store.stream())
    store.rebuild_normalized()
    assert list(store.stream()) == before and len(before) == 2


def test_trade_event_round_trips_through_store(store):
    trade = MarketTrade(1, 5, "mock", "r1", "0xc", ("1", "2"), "SELL", 412_000, 9_000_000, 4)
    store.add(trade)
    assert list(store.stream()) == [trade]
