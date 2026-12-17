import json

from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.events import EventStore
from rfqbot.types import FeedGap, LegPrice, LegSettled, MarketTrade, RfqReceived

REQUEST = {
    "type": "RFQ_REQUEST", "rfq_id": "r1", "requestor_public_id": "u1", "leg_position_ids": ["11", "22"],
    "condition_id": "0xc", "yes_position_id": "9", "no_position_id": "10", "direction": "BUY", "side": "YES",
    "requested_size": {"unit": "notional", "value_e6": "100000000"}, "submission_deadline": 1_000_400,
}
TRADE = {
    "type": "RFQ_TRADE", "rfq_id": "r1", "requester_id": "u1", "condition_id": "0xc",
    "leg_position_ids": ["11", "22"], "direction": "BUY", "side": "YES", "price_e6": "412000",
    "size_e6": "242700000", "executed_at": 1_005_000,
}


def rfq(msg):
    return NORMALIZERS["rfq_ws"](json.dumps(msg), 7, 1_000_000, "live")


def test_buy_request_is_sized_in_dollars():
    assert rfq(REQUEST) == [RfqReceived(
        7, 1_000_000, "live", "r1", "0xc", ("11", "22"), "BUY", "notional", 100_000_000, 1_000_400)]


def test_sell_request_is_sized_in_shares():
    [event] = rfq({**REQUEST, "direction": "SELL", "requested_size": {"unit": "shares", "value_e6": "5000000"}})
    assert (event.direction, event.size_unit, event.size_e6) == ("SELL", "shares", 5_000_000)


def test_trade_broadcast():
    assert rfq(TRADE) == [MarketTrade(
        7, 1_000_000, "live", "r1", "0xc", ("11", "22"), "BUY", 412_000, 242_700_000, 1_005_000)]


def test_unknown_message_type_returns_nothing():
    assert rfq({"type": "SOMETHING_NEW", "x": 1}) == []


def test_request_with_invalid_values_is_rejected_by_the_store_but_kept_raw(tmp_path):
    store = EventStore(tmp_path / "e.db", NORMALIZERS)
    for bad in ({"direction": "HOLD"}, {"leg_position_ids": []}, {"leg_position_ids": "1122"},
                {"requested_size": {"unit": "notional", "value_e6": "-5"}}):
        store.record("live", "rfq_ws", json.dumps({**REQUEST, **bad}), 1)
    assert list(store.stream()) == []
    assert store.db.execute("SELECT count(*) FROM raw_messages").fetchone()[0] == 4


def test_internal_record_kinds_round_trip(tmp_path):
    store = EventStore(tmp_path / "e.db", NORMALIZERS)
    store.record("live", "leg_price", json.dumps({
        "leg_id": "11", "bid_e6": 400_000, "ask_e6": None, "bid_depth_e6": 5, "ask_depth_e6": 0,
        "confirmed_ms": 9, "kind": "book"}), 10)
    store.record("live", "settlement", json.dumps({"leg_id": "11", "payout_e6": 500_000}), 11)
    store.record("live", "gap", json.dumps({"start_ms": 5, "end_ms": None}), 12)
    assert list(store.stream()) == [
        LegPrice(1, 10, "live", "11", 400_000, None, 5, 0, 9, "book"),
        LegSettled(2, 11, "live", "11", 500_000),
        FeedGap(3, 12, "live", 5, None),
    ]
