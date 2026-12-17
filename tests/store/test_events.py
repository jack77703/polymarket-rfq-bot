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


def test_receive_time_never_goes_backwards_so_live_order_equals_replay_order(store):
    for leg, ms in (("a", 30), ("b", 10), ("c", 40)):
        settle(store, leg, ms)
    assert [(e.leg_id, e.recv_ms) for e in store.stream()] == [("a", 30), ("b", 30), ("c", 40)]


def test_polling_after_each_write_sees_every_event_once_in_replay_order(store):
    seen, last = [], 0
    for leg, ms in (("a", 100), ("b", 90), ("c", 95)):
        settle(store, leg, ms)
        for e in store.stream(after_seq=last):
            seen.append(e.leg_id)
            last = e.seq
    assert seen == [e.leg_id for e in store.stream()] == ["a", "b", "c"]


def test_several_events_from_one_message_keep_their_order(tmp_path):
    def many(payload, seq, recv_ms, source):
        return [LegSettled(seq, recv_ms, source, leg, 0) for leg in ("z", "a", "m")]

    s = EventStore(tmp_path / "e.db", {"many": many})
    s.record("mock", "many", "{}", 5)
    assert [e.leg_id for e in s.stream()] == ["z", "a", "m"]


@pytest.mark.parametrize("bad", [{"payout": 2**70}, {"leg": {"x": 1}}, {"leg": "\ud800"}, []])
def test_hostile_payload_is_kept_raw_and_does_not_break_recording_or_rebuild(store, bad):
    payload = json.dumps(bad if bad == [] else {"leg": "x", "payout": 1, **bad})
    settle(store, "a", 1)
    store.record("mock", "settle", payload, 2)
    settle(store, "b", 3)
    store.rebuild_normalized()
    assert [e.leg_id for e in store.stream()] == ["a", "b"]


def test_one_bad_event_in_a_message_stores_none_of_them(tmp_path):
    def half(payload, seq, recv_ms, source):
        return [LegSettled(seq, recv_ms, source, "ok", 0), LegSettled(seq, recv_ms, source, "big", 2**70)]

    s = EventStore(tmp_path / "e.db", {"half": half})
    s.record("mock", "half", "{}", 5)
    assert list(s.stream()) == [] and s.db.execute("SELECT count(*) FROM settlements").fetchone()[0] == 0


def test_storage_failure_is_not_swallowed(store):
    store.db.execute("DROP TABLE events")
    with pytest.raises(sqlite3.OperationalError):
        settle(store, "a", 1)


def test_sources_do_not_hide_each_other(store):
    settle(store, "a", 1, "dune")
    settle(store, "a", 2, "live")
    store.record("dune", "rfq", '{"id":"r1"}', 3)
    store.record("live", "rfq", '{"id":"r1"}', 4)
    assert [type(e).__name__ for e in store.stream(sources=["live"])] == ["LegSettled", "RfqReceived"]


def test_message_saved_before_a_crash_is_normalized_on_reopen(tmp_path):
    path = tmp_path / "e.db"
    s = EventStore(path, {"settle": _settled})
    s.append_raw("mock", "settle", '{"leg":"a","payout":0}', 7)
    s.close()
    assert [e.leg_id for e in EventStore(path, {"settle": _settled}).stream()] == ["a"]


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


def test_rebuild_normalized_restores_damaged_tables(store):
    store.record("mock", "rfq", '{"id":"r1"}', 10)
    settle(store, "a", 12)
    before = list(store.stream())
    store.db.execute("DELETE FROM events")
    store.db.execute("UPDATE rfqs SET direction='SELL'")
    store.rebuild_normalized()
    assert list(store.stream()) == before and len(before) == 2
    assert store.db.execute("SELECT direction FROM rfqs").fetchone()[0] == "BUY"


def test_rebuild_without_normalizers_is_refused(tmp_path):
    with pytest.raises(ValueError, match="normalizers"):
        EventStore(tmp_path / "e.db").rebuild_normalized()


def test_trade_event_round_trips_through_store(store):
    trade = MarketTrade(1, 5, "mock", "r1", "0xc", ("1", "2"), "SELL", 412_000, 9_000_000, 4)
    store.add(trade)
    assert list(store.stream()) == [trade]
