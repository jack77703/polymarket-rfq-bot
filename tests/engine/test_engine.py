from dataclasses import replace

import numpy as np
import pytest

from rfqbot.config import DEFAULT
from rfqbot.engine.engine import Engine
from rfqbot.pricing.correlation import fit
from rfqbot.pricing.quote import Plan
from rfqbot.store.decisions import TABLES, DecisionStore
from rfqbot.types import E6, FeedGap, LegPrice, LegSettled, MarketInfo, MarketTrade, RfqReceived

T0 = 1_790_000_000_000
START = T0 + 3_600_000 * 5
CFG = replace(DEFAULT, scenario_draws=500)


def independent(legs, probs, model, n, seed, siblings=()):
    u = np.random.default_rng(seed).random((n, len(legs)))
    return (u < [probs[x.leg_id] for x in legs]).astype(float)


class Rig:
    """Feeds hand-written events to an engine and reads back its decisions."""

    def __init__(self, path=":memory:", mode="conservative", latency=None):
        self.store = DecisionStore(path)
        self.events, self.seq = [], 0
        self.engine = Engine(CFG, lambda ms: fit([], ms, CFG), self.store, mode, sample=independent,
                             latency=latency)

    def send(self, cls, ms, *args, **kw):
        self.seq += 1
        event = cls(self.seq, T0 + ms, "mock", *args, **kw)
        self.events.append(event)
        self.engine.on_event(event)

    def market(self, leg, ms=0, event=None, **kw):
        self.send(MarketInfo, ms, leg, f"m-{leg}", event or f"e-{leg}", "Yes", 0, f"Will {leg} happen?", "", "",
                  None, ("politics",), kw.get("start_ms", START), False, "enabled")

    def price(self, leg, mid=0.6, ms=0):
        self.send(LegPrice, ms, leg, round((mid - 0.005) * E6), round((mid + 0.005) * E6), 9_000 * E6, 9_000 * E6,
                  T0 + ms)

    def rfq(self, name="r1", ms=1_000, legs=("a", "b"), direction="BUY", size=100):
        unit = "notional" if direction == "BUY" else "shares"
        self.send(RfqReceived, ms, name, f"c-{name}", tuple(legs), direction, unit, size * E6, T0 + ms + 400)

    def trade(self, name="r1", ms=3_000, price=0.9, size=1_000, direction="BUY", legs=("a", "b")):
        self.send(MarketTrade, ms, name, f"c-{name}", tuple(legs), direction, round(price * E6), size * E6, T0 + ms)

    def ready(self):
        for leg in ("a", "b"):
            self.market(leg)
            self.price(leg)
        return self

    def rows(self, table):
        return self.store.rows(table)

    def states(self, name="r1"):
        return [r["state"] for r in self.rows("lifecycle") if r["rfq_id"] == name]


@pytest.fixture
def rig():
    return Rig().ready()


def test_quote_is_stored_with_its_explanation(rig):
    rig.rfq()
    [q] = rig.rows("quotes")
    assert q["fair_e6"] == pytest.approx(360_000, abs=2_000) and q["quote_e6"] > q["fair_e6"]
    assert q["ready_ms"] - q["made_ms"] == 100 and q["in_time"] == 1
    assert q["shares_e6"] > 0 and q["expected_edge_e6"] > 0 and "Standard margin" in q["adjustments"]
    assert rig.states() == ["RECEIVED", "QUOTED"]


def test_better_price_than_the_trade_fills_at_our_price(rig):
    rig.rfq()
    rig.trade(size=20)
    [f], [q] = rig.rows("fills"), rig.rows("quotes")
    assert (f["side"], f["shares_e6"], f["price_e6"]) == ("NO", 20 * E6, E6 - q["quote_e6"])
    assert rig.rows("rfqs")[0]["market"] == "EXECUTED"
    assert rig.engine.portfolio.exposure("total", "pending") == {}


def test_worse_price_than_the_trade_does_not_fill_and_frees_capital(rig):
    rig.rfq()
    rig.trade(price=0.2)
    assert rig.rows("fills") == [] and rig.engine.portfolio.available_e6 == 50_000 * E6
    assert rig.rows("rfqs")[0]["market"] == "EXECUTED"


def test_no_trade_expires_after_the_grace_period(rig):
    rig.rfq()
    rig.price("a", ms=1_400 + 131_000 - 1)
    assert rig.rows("rfqs")[0]["market"] is None
    rig.price("a", ms=1_400 + 131_000)
    assert rig.states()[-1] == "EXPIRED" and rig.engine.portfolio.exposure("total", "pending") == {}


def test_trades_reported_late_cannot_break_a_limit(rig):
    """Capital stays reserved until the outcome is known, however long the report takes."""
    for i in range(30):
        rig.rfq(f"r{i}", ms=1_000 + i * 2_000, size=2_000)
    for i in range(30):
        rig.trade(f"r{i}", ms=61_000 + i * 2_000, size=5_000)
    assert len(rig.rows("fills")) >= 3
    assert max(rig.engine.portfolio.exposure("market", "executed").values()) <= 1_500 * E6


def test_trades_reported_after_expiry_cannot_break_a_limit(rig):
    """The capital is free again by then, so each fill must fit the limits as they are now."""
    for i in range(30):
        rig.price("a", ms=i * 200_000)
        rig.price("b", ms=i * 200_000)
        rig.rfq(f"r{i}", ms=1_000 + i * 200_000, size=2_000)
    rig.price("a", ms=8_000_000)
    assert {r["market"] for r in rig.rows("rfqs")} == {"EXPIRED"}
    for i in range(30):
        rig.trade(f"r{i}", ms=8_000_000 + i * 1_000, size=5_000)
    assert len(rig.rows("fills")) >= 2
    assert max(rig.engine.portfolio.exposure("market", "executed").values()) <= 1_500 * E6
    assert {r["market"] for r in rig.rows("rfqs")} == {"EXECUTED"}
    assert "NOT_FILLED" in rig.states("r29")


def test_expiry_that_happened_during_an_outage_becomes_unknown(rig):
    """After the laptop sleeps, timers run before the gap is reported."""
    rig.rfq()
    rig.send(FeedGap, 3_600_000, T0 + 1_900, T0 + 3_600_000)
    assert rig.rows("rfqs")[0]["market"] == "UNKNOWN" and rig.states()[-1] == "UNKNOWN"


def test_expiry_before_an_outage_stays_expired(rig):
    rig.rfq()
    rig.send(FeedGap, 3_600_000, T0 + 200_000, T0 + 3_600_000)
    assert rig.rows("rfqs")[0]["market"] == "EXPIRED"


def test_every_rfq_close_to_an_outage_is_flagged_even_if_it_traded(rig):
    rig.rfq("early", ms=1_000)
    rig.rfq("traded", ms=500_000)
    rig.trade("traded", ms=502_000)
    rig.rfq("open", ms=503_000)
    rig.send(FeedGap, 510_000, T0 + 505_000, None)
    assert {r["rfq_id"]: r["near_gap"] for r in rig.rows("rfqs")} == {"early": 0, "traded": 1, "open": 1}


def test_latencies_survive_a_rebuild_that_is_interrupted(tmp_path):
    a = Rig(tmp_path / "d.db", latency=lambda rfq, rev, ms: 150).ready()
    a.rfq()
    a.store.commit()
    b = Rig(tmp_path / "d.db", latency=lambda rfq, rev, ms: 999)  # starts over, then crashes at once
    b.store.commit()
    assert b.store.latencies(b.store.run) == {("r1", 1): 150}


def test_open_positions_are_revalued_within_five_minutes(rig):
    rig.rfq()
    rig.trade()
    before = rig.engine.equity_e6()
    rig.price("a", 0.9, ms=20_000)
    rig.price("z", ms=400_000)
    assert rig.engine.equity_e6() < before


def test_late_trade_after_expiry_appends_a_correction(rig):
    rig.rfq()
    rig.trade(ms=300_000)
    assert rig.states()[-3:] == ["EXPIRED", "EXECUTED", "FILLED"]
    assert rig.rows("rfqs")[0]["market"] == "EXECUTED" and len(rig.rows("fills")) == 1


def test_price_that_arrives_after_the_rfq_but_in_time_is_used():
    rig = Rig()
    rig.rfq()
    for leg in ("a", "b"):
        rig.market(leg, ms=1_100)
        rig.price(leg, ms=1_150)
    assert rig.states() == ["RECEIVED", "QUOTED"]


def test_rfq_without_prices_is_rejected_at_the_deadline():
    rig = Rig()
    rig.rfq()
    rig.price("z", ms=2_000)
    [r] = rig.rows("rfqs")
    assert (r["decision"], r["reason"]) == ("REJECTED", "NO_MARKET_DATA")


def test_quote_ready_after_the_deadline_is_late_and_never_fills():
    rig = Rig()
    rig.rfq()
    for leg in ("a", "b"):
        rig.market(leg, ms=1_300)
        rig.price(leg, ms=1_350)
    rig.trade()
    assert rig.rows("rfqs")[0]["decision"] == "LATE" and rig.rows("fills") == []


def test_one_tick_leg_move_stores_a_revision_with_its_reason(rig):
    rig.rfq()
    rig.price("a", 0.6005, ms=1_050)
    rig.price("a", 0.62, ms=1_100)
    quotes = rig.rows("quotes")
    assert [q["revision"] for q in quotes] == [1, 2] and quotes[1]["quote_e6"] > quotes[0]["quote_e6"]
    assert "0.600" in quotes[1]["why"] and "0.620" in quotes[1]["why"]


def test_revision_after_the_deadline_does_not_affect_the_fill(rig):
    rig.rfq()
    rig.price("a", 0.5, ms=1_600)
    rig.trade()
    quotes = rig.rows("quotes")
    assert [q["in_time"] for q in quotes] == [1, 0]
    assert rig.rows("fills")[0]["price_e6"] == E6 - quotes[0]["quote_e6"]


def test_cancel_in_time_prevents_a_fill(rig):
    rig.rfq()
    rig.send(LegPrice, 1_050, "a", None, 600_000, 0, 9_000 * E6, T0 + 1_050)
    rig.trade()
    assert rig.rows("quotes")[-1]["action"] == "CANCEL" and rig.states()[2] == "CANCELLED"
    assert rig.rows("fills") == [] and rig.rows("rfqs")[0]["decision"] == "CANCELLED"


def test_cancel_after_the_deadline_does_not_avoid_the_fill(rig):
    rig.rfq()
    rig.send(LegPrice, 1_800, "a", None, 600_000, 0, 9_000 * E6, T0 + 1_800)
    assert rig.engine.portfolio.exposure("total", "pending") != {}
    rig.trade()
    assert len(rig.rows("fills")) == 1 and rig.rows("rfqs")[0]["decision"] == "QUOTED"


def test_gap_during_an_open_rfq_marks_it_unknown_and_frees_capital(rig):
    rig.rfq()
    rig.send(FeedGap, 2_000, T0 + 1_900, None)
    assert rig.states()[-1] == "UNKNOWN" and rig.engine.portfolio.exposure("total", "pending") == {}
    rig.price("a", ms=400_000)
    assert rig.states()[-1] == "UNKNOWN"


def test_rfq_received_after_a_gap_is_unaffected_by_it(rig):
    rig.rfq(ms=5_000)
    rig.send(FeedGap, 5_100, T0 + 1_000, T0 + 4_000)
    assert "UNKNOWN" not in rig.states()


def test_trade_for_an_unseen_rfq_is_ignored(rig):
    rig.trade("ghost")
    assert rig.rows("fills") == [] and rig.rows("rfqs") == []


def test_repeated_rfq_is_quoted_once(rig):
    rig.rfq()
    rig.rfq(ms=1_010)
    assert len(rig.rows("rfqs")) == 1 and len(rig.rows("quotes")) == 1


def test_sell_request_means_we_buy_yes(rig):
    rig.rfq(direction="SELL")
    rig.trade(direction="SELL", price=0.1)
    [f] = rig.rows("fills")
    assert f["side"] == "YES" and f["price_e6"] < 360_000


def test_settlement_pays_and_is_stored(rig):
    rig.rfq()
    rig.trade()
    rig.send(LegSettled, 9_000_000, "a", 0)
    [f], [s] = rig.rows("fills"), rig.rows("settlements")
    assert s["pnl_e6"] == f["shares_e6"] - f["cost_e6"] > 0
    assert rig.rows("snapshots")[-1]["realized_e6"] == s["pnl_e6"]


def test_full_market_rejects_and_names_the_limit(rig):
    for i in range(8):
        rig.rfq(f"r{i}", ms=1_000 + i * 10, size=2_000)
    reasons = [r["reason"] for r in rig.rows("rfqs") if r["decision"] == "REJECTED"]
    rig.price("z", ms=5_000)
    reasons = {r["reason"] for r in rig.rows("rfqs") if r["decision"] == "REJECTED"}
    assert reasons == {"LIMIT_MARKET"}
    assert max(rig.engine.portfolio.exposure("market", "pending").values()) <= 1_500 * E6


def test_hourly_snapshots_are_written_during_quiet_periods(rig):
    rig.price("a", ms=3 * 3_600_000 + 5)
    assert len(rig.rows("snapshots")) >= 3


def test_started_game_is_not_quoted(rig):
    rig.market("a", start_ms=T0)
    rig.rfq()
    rig.price("z", ms=2_000)
    assert rig.rows("rfqs")[0]["reason"] == "IN_PLAY"


def test_rebuilding_from_the_events_reaches_the_same_decisions(tmp_path):
    slow = {("r1", 1): 150}
    a = Rig(latency=lambda rfq, rev, ms: slow.get((rfq, rev), 120)).ready()
    a.rfq()
    a.price("a", 0.62, ms=1_100)
    a.trade()
    a.rfq("r2", ms=4_000)
    a.send(LegSettled, 9_000_000, "a", E6)
    known = a.store.latencies(a.store.run)
    b = Rig(latency=lambda rfq, rev, ms: known[rfq, rev])
    for event in a.events:
        b.engine.on_event(event)
    for table in TABLES:
        assert a.rows(table) == b.rows(table), table


class FixedPlan:
    def __init__(self, plan):
        self.result, self.seen = plan, []

    def plan(self, fair, x):
        self.seen.append(x)
        return self.result


def test_a_corrected_fair_price_does_not_change_how_positions_are_valued():
    rig = Rig().ready()
    rig.engine.strategy = FixedPlan(Plan("why", fair=0.30))
    rig.rfq()
    rig.trade(size=20)
    assert rig.rows("fills")
    opened = rig.engine.equity_e6()
    rig.engine._mark_book()
    assert rig.engine.equity_e6() == pytest.approx(opened, abs=E6 // 100)


def test_strategies_see_every_request_size_in_dollars():
    rig = Rig().ready()
    rig.engine.strategy = FixedPlan(None)
    rig.rfq("buy", size=36)
    rig.rfq("sell", ms=1_100, direction="SELL", size=100)  # shares worth 0.36 each
    bought, sold = rig.engine.strategy.seen[0], rig.engine.strategy.seen[-1]
    assert bought[5] == 1 and sold[5] == -1 and bought[6] == pytest.approx(sold[6], abs=0.01)
