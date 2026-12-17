import json

from rfqbot.sources.dune import import_dune
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.events import EventStore
from rfqbot.types import LegPrice, LegSettled, MarketTrade, RfqReceived

HEADER = "block_time,tx_hash,evt_index,market_id,outcome,trader_side,price,shares,amount,legs\n"
A, B = "1" * 30, "2" * 30
ROWS = (f"2026-12-14 12:00:10.000 UTC,0xaa,5,0xc1,Yes,BUY,0.31,100,31,[{A} {B}]\n"
        f"2026-12-14 12:10:00.000 UTC,0xbb,6,0xc2,No,BUY,0.7,10,7,[{A} {B}]\n"
        f"2026-12-14 12:20:00.000 UTC,0xcc,7,0xc3,Yes,SELL,0.28,50,14,[{A} 99999999999]\n"
        f"2026-12-14 12:30:00.000 UTC,0xdd,8,0xc4,Yes,SELL,0.28,50,14,\"[{A}, {B}]\"\n")
T = 1_797_249_610_000  # 2026-12-14 12:00:10 UTC


class FakeClient:
    async def markets_by_legs(self, legs):
        return [{"conditionId": f"m{x[0]}", "question": f"q{x[0]}", "outcomes": '["Yes", "No"]',
                 "positionIds": [x, x + "0"], "clobTokenIds": json.dumps([f"t{x[0]}", "n"]), "closed": True,
                 "closedTime": "2026-12-15 00:00:00+00", "events": [{"id": x[0], "slug": f"e{x[0]}"}],
                 "tags": [{"slug": "politics"}], "comboStatus": "enabled"} for x in (A, B) if x in legs]

    async def event_by_slug(self, slug):
        return []

    async def price_history(self, token, start_s, end_s, bucket_s):
        return [{"timestamp": s, "price": 0.5} for s in range(start_s // 60 * 60, end_s, 60)]

    async def resolutions(self, conditions):
        return [{"condition_id": "m1", "status": "resolved", "payouts": [1_000_000, 0]}]


async def load(tmp_path):
    (tmp_path / "d.csv").write_text(HEADER + ROWS)
    store = EventStore(":memory:", NORMALIZERS)
    return await import_dune(tmp_path / "d.csv", store, FakeClient()), list(store.stream())


async def test_row_becomes_an_rfq_then_a_trade(tmp_path):
    summary, events = await load(tmp_path)
    rfq = next(e for e in events if isinstance(e, RfqReceived))
    trade = next(e for e in events if isinstance(e, MarketTrade))
    assert rfq.rfq_id == trade.rfq_id == "0xaa:5" and rfq.source == "dune"
    assert (rfq.recv_ms, trade.recv_ms) == (T - 5_000, T)
    assert (rfq.direction, rfq.size_unit, rfq.size_e6) == ("BUY", "notional", 31_000_000)
    assert (trade.price_e6, trade.size_e6) == (310_000, 100_000_000)
    assert summary.imported == 2


async def test_rows_we_cannot_use_are_counted_by_reason(tmp_path):
    summary, events = await load(tmp_path)
    assert summary.skipped == {"traded the No side": 1, "a leg has no market record": 1}
    assert [e.direction for e in events if isinstance(e, RfqReceived)] == ["BUY", "SELL"]


async def test_leg_prices_come_from_before_the_rfq(tmp_path):
    _, events = await load(tmp_path)
    prices = [e for e in events if isinstance(e, LegPrice)]
    assert prices and all(p.kind == "bar" and p.bid_e6 == p.ask_e6 == 500_000 for p in prices)
    assert all(p.confirmed_ms < p.recv_ms for p in prices)


async def test_results_appear_only_after_the_market_closed(tmp_path):
    _, events = await load(tmp_path)
    [done] = [e for e in events if isinstance(e, LegSettled)]
    assert done.leg_id == A and done.payout_e6 == 1_000_000 and done.recv_ms > T + 11 * 3_600_000
