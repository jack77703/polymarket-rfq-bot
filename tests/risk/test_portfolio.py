import random
from dataclasses import replace

from rfqbot.risk.portfolio import Portfolio, Position
from rfqbot.types import E6
from tests.risk.helpers import info, politics


def position(rfq="r1", side="NO", shares=100, price=0.588, legs=("a", "b"), fair=0.387):
    return Position(rfq, side, shares * E6, round(shares * price * E6), tuple(legs), round(fair * E6), 1)


def book(*positions):
    p = Portfolio(50_000 * E6)
    for x in positions:
        p.fill(x, [info(leg) for leg in x.leg_ids])
    return p


def test_fill_locks_the_full_cost():
    p = book(position())
    assert p.cash_e6 == 50_000 * E6 - 58_800_000 and p.locked_e6 == 58_800_000


def test_exposure_counts_full_loss_in_every_market_and_event():
    p = book(position(legs=("a", "b")))
    assert p.exposure("market", "executed") == {"m-a": 58_800_000, "m-b": 58_800_000}
    assert p.exposure("event", "executed") == {"game:1": 58_800_000}
    assert p.exposure("total", "executed") == {"total": 58_800_000}


def test_a_market_with_two_themes_counts_toward_both():
    p = Portfolio(50_000 * E6)
    p.reserve("r", [replace(politics("x", "e1"), tags=("politics", "iran", "trump"))], 10 * E6)
    assert p.exposure("theme", "pending") == {"theme:iran": 10 * E6, "theme:trump": 10 * E6}


def test_pending_and_executed_are_tracked_apart():
    p = book(position())
    p.reserve("r2", [info("a")], 10 * E6)
    assert p.exposure("market", "pending") == {"m-a": 10 * E6}
    assert p.available_e6 == p.cash_e6 - 10 * E6
    p.release("r2")
    assert p.exposure("market", "pending") == {} and p.available_e6 == p.cash_e6


def test_new_reservation_replaces_the_old_one_for_the_same_rfq():
    p = Portfolio(50_000 * E6)
    p.reserve("r1", [info("a")], 10 * E6)
    p.reserve("r1", [info("a")], 4 * E6)
    assert p.exposure("total", "pending") == {"total": 4 * E6}


def test_fill_releases_its_own_reservation():
    p = Portfolio(50_000 * E6)
    p.reserve("r1", [info("a"), info("b")], 90 * E6)
    p.fill(position(), [info("a"), info("b")])
    assert p.exposure("total", "pending") == {}


def test_no_side_wins_as_soon_as_one_leg_loses():
    p = book(position())
    [done] = p.settle_leg("a", 0)
    assert (done.payout_e6, done.pnl_e6) == (100 * E6, 41_200_000)
    assert p.cash_e6 == 50_000 * E6 + 41_200_000 and p.positions == {} and p.realized_e6 == 41_200_000
    assert p.settle_leg("b", E6) == []


def test_no_side_loses_everything_when_all_legs_win():
    p = book(position())
    assert p.settle_leg("a", E6) == []
    [done] = p.settle_leg("b", E6)
    assert (done.payout_e6, done.pnl_e6) == (0, -58_800_000)


def test_half_payout_multiplies_into_the_combo():
    p = book(position("yes", "YES", price=0.3), position("no", "NO", price=0.6))
    p.settle_leg("a", E6 // 2)
    done = {x.rfq_id: x.payout_e6 for x in p.settle_leg("b", E6 // 2)}
    assert done == {"yes": 25 * E6, "no": 75 * E6}


def test_leg_that_settled_before_the_fill_still_counts():
    p = Portfolio(50_000 * E6)
    p.settle_leg("a", 0)
    [done] = p.fill(position(), [info("a"), info("b")])
    assert done.payout_e6 == 100 * E6


def test_equity_values_open_positions_at_the_given_fair_price():
    p = book(position(side="NO", shares=100, price=0.588))
    assert p.equity_e6({"r1": 400_000}) == 50_000 * E6 - 58_800_000 + 60 * E6
    assert p.equity_e6({}) == 50_000 * E6 - 58_800_000 + 61_300_000  # falls back to fair at the fill


def test_cash_and_positions_always_reconcile():
    rng = random.Random(4)
    p, legs, realized = Portfolio(50_000 * E6), [f"L{i}" for i in range(30)], 0
    settled = set()
    for i in range(300):
        if rng.random() < 0.7:
            chosen = rng.sample(legs, 2)
            x = position(f"r{i}", rng.choice(["YES", "NO"]), rng.randint(1, 50), rng.uniform(0.05, 0.9), chosen)
            realized += sum(d.pnl_e6 for d in p.fill(x, [info(leg) for leg in chosen]))
        elif rng.random() < 0.3 and len(settled) < 25:
            leg = rng.choice([x for x in legs if x not in settled])
            settled.add(leg)
            realized += sum(d.pnl_e6 for d in p.settle_leg(leg, rng.choice([0, E6, E6 // 2])))
        assert p.cash_e6 + p.locked_e6 == 50_000 * E6 + realized == 50_000 * E6 + p.realized_e6
        assert sum(x.cost_e6 for x in p.positions.values()) == p.locked_e6
