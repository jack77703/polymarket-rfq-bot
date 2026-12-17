import random

import pytest

from rfqbot.config import DEFAULT
from rfqbot.risk.limits import decide_size, touched_usage
from rfqbot.risk.portfolio import Portfolio, Position
from rfqbot.types import E6
from tests.risk.helpers import info, politics

CASH = 50_000 * E6


def size(p, direction="BUY", quote=0.412, amount=100, legs=None, es=0, fall=0):
    legs = legs or [info("a"), info("b", event="game:2")]
    return decide_size(direction, round(quote * E6), amount * E6, legs, p, es, fall, DEFAULT)


def loaded(dollars, leg="a", event="game:1", kind=info):
    p = Portfolio(CASH)
    p.fill(Position("old", "NO", dollars * 2 * E6, dollars * E6, (leg,), 1, 1), [kind(leg, event=event)])
    return p


def test_buy_locks_one_minus_quote_per_share():
    d = size(Portfolio(CASH))
    assert d.shares_e6 == 100 * E6 * E6 // 412_000 and d.response == "NORMAL"
    assert d.loss_e6 == pytest.approx(142.72 * E6, abs=0.01 * E6)


def test_sell_locks_the_quote_per_share():
    d = size(Portfolio(CASH), "SELL", 0.30, 100)
    assert (d.shares_e6, d.loss_e6) == (100 * E6, 30 * E6)


def test_100_dollars_at_one_cent_is_capped_at_500_dollars_of_loss():
    d = size(Portfolio(CASH), quote=0.01)
    assert d.loss_e6 <= 500 * E6 and d.shares_e6 == pytest.approx(505.05 * E6, abs=0.01 * E6)
    assert d.binding_limit == "rfq"


def test_limits_count_pending_plus_executed():
    p = loaded(1_000)
    p.reserve("x", [info("a")], 300 * E6)
    assert touched_usage([info("a")], p, 0, DEFAULT) == pytest.approx(1_300 / 1_500)


def test_usage_bands():
    for dollars, response in ((700, "NORMAL"), (800, "WIDEN"), (1_200, "REDUCE"), (1_500, "REJECT")):
        assert size(loaded(dollars)).response == response


def test_size_shrinks_linearly_between_75_and_100_percent():
    legs = [info("a"), info("b", event="game:2")]
    d = size(loaded(1_350), amount=10, legs=legs)  # 90% used, so 40% of the requested size
    assert d.shares_e6 == pytest.approx(0.4 * 10 * E6 / 0.412, rel=1e-6)


def test_event_limit_adds_up_over_different_markets():
    p = Portfolio(CASH)
    for i, leg in enumerate("cdef"):
        p.fill(Position(str(i), "NO", 900 * E6, 624 * E6, (leg,), 1, 1), [info(leg)])
    d = size(p, legs=[info("a"), info("b", event="game:2")])
    assert d.response == "REJECT" and d.binding_limit == "event"


def test_theme_limit_spans_events():
    p = Portfolio(CASH)
    for i in range(4):
        p.fill(Position(str(i), "NO", 2_000 * E6, 1_250 * E6, (f"p{i}",), 1, 1), [politics(f"p{i}", f"e{i}")])
    d = size(p, legs=[politics("new", "e9"), info("b", event="game:2")])
    assert d.response == "REJECT" and d.binding_limit == "theme"


def test_unrelated_exposure_does_not_affect_a_new_trade():
    assert size(loaded(1_500, leg="z", event="game:9")).response == "NORMAL"


def test_portfolio_risk_limit_rejects():
    d = size(Portfolio(CASH), es=5_000 * E6)
    assert d.response == "REJECT" and d.binding_limit == "expected_shortfall"


def test_pending_quotes_count_by_their_chance_of_filling_in_the_portfolio_limit():
    p = Portfolio(CASH)
    for i in range(10):
        p.reserve(f"r{i}", [info(f"x{i}", event=f"game:{i + 10}")], 500 * E6)
    assert size(p, es=1_000 * E6).response == "NORMAL"
    assert size(p, es=3_000 * E6).binding_limit == "expected_shortfall"


def test_daily_fall_stops_quotes():
    d = size(Portfolio(CASH), fall=2_500 * E6)
    assert d.response == "REJECT" and d.binding_limit == "daily_loss"


def test_tiny_remaining_room_is_rejected_and_names_the_limit():
    d = size(Portfolio(50_000_000 // 100), legs=[info("a")])
    assert d.response == "REJECT" and d.binding_limit == "cash" and d.shares_e6 == 0


def test_no_limit_is_ever_exceeded_by_random_requests():
    rng = random.Random(7)
    p = Portfolio(CASH)
    legs = [info(f"L{i}", event=f"game:{i // 4}") for i in range(60)]
    legs += [politics(f"P{i}", f"e{i}") for i in range(12)]
    open_rfqs = []
    for i in range(1_500):
        chosen = rng.sample(legs, rng.randint(2, 4))
        quote = rng.uniform(0.01, 0.95)
        d = size(p, rng.choice(["BUY", "SELL"]), quote, rng.randint(1, 3_000), chosen)
        if d.shares_e6:
            p.reserve(f"r{i}", chosen, d.loss_e6)
            open_rfqs.append((f"r{i}", d, chosen))
        if open_rfqs and rng.random() < 0.4:
            rfq, d, chosen = open_rfqs.pop(rng.randrange(len(open_rfqs)))
            if rng.random() < 0.5:
                p.release(rfq)
            else:
                p.fill(Position(rfq, "NO", d.shares_e6, d.loss_e6, tuple(x.leg_id for x in chosen), 1, 1), chosen)
        for kind, limit in (("market", 1_500), ("event", 2_500), ("theme", 5_000), ("total", 30_000)):
            pending, executed = p.exposure(kind, "pending"), p.exposure(kind, "executed")
            for key in pending.keys() | executed.keys():
                assert pending.get(key, 0) + executed.get(key, 0) <= limit * E6, (kind, key)
        assert p.available_e6 >= 0
    assert len(p.positions) > 20
