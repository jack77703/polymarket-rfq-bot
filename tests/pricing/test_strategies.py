"""The learned strategies: what they may learn from, and how their choice reaches the quote."""

import numpy as np
import pytest

from rfqbot.config import DEFAULT
from rfqbot.pricing.combo import ComboPrice
from rfqbot.pricing.legs import LegEstimate, RejectReason
from rfqbot.pricing.quote import InventoryView, Plan, build_quote
from rfqbot.pricing.strategies import (
    MARGINS,
    LearnedMargin,
    RecalibratedFair,
    beats,
    edges,
    features,
    known_before,
    load_trades,
    loss_to_informed,
    save_trades,
)

PRICE = ComboPrice(0.36, 0.40, 0.39, 0.41, (("a", 0.01), ("b", 0.01)), 0)
ESTS = {k: LegEstimate(k, 0.6, 0.01) for k in "ab"}


def trade(i, gap, paid=0.0, ms=0, traded_ms=10, known=20):
    fair = 0.4
    return {"id": str(i), "ms": ms, "traded_ms": traded_ms, "event": f"e{i}", "side": 1, "fair": fair,
            "independent": 0.36, "traded": fair + gap, "gap": gap, "ours": 0.02, "shares": 10.0, "paid": paid,
            "known": known, "x": features(fair, 0.36, 0.39, 0.41, 2, False, 1, 100, "nfl")}


def many(gap_of, paid_of, n=400):
    rng = np.random.default_rng(1)
    return [trade(i, gap_of(rng), paid_of(rng)) for i in range(n)]


@pytest.mark.parametrize("direction, sign", [("BUY", 1), ("SELL", -1)])
def test_learned_margin_replaces_the_usual_ones_and_the_steps_still_add_up(direction, sign):
    q = build_quote(direction, PRICE, ESTS, InventoryView(0, True), DEFAULT, Plan("why", margin=0.02))
    assert q.quote_e6 == 400_000 + sign * 20_000
    assert q.independent_e6 + sum(a.amount_e6 for a in q.adjustments) == q.quote_e6
    names = [a.name for a in q.adjustments]
    assert "learned_margin" in names and "base_margin" not in names


def test_new_fair_price_is_shown_as_its_own_step_and_edge_is_measured_from_it():
    q = build_quote("BUY", PRICE, ESTS, InventoryView(0, True), DEFAULT, Plan("why", fair=0.45))
    assert q.fair_e6 == 450_000 and q.edge_per_share_e6 == q.quote_e6 - 450_000 > 0
    assert q.independent_e6 + sum(a.amount_e6 for a in q.adjustments) == q.quote_e6


def test_inventory_still_widens_a_learned_margin():
    calm, full = (build_quote("BUY", PRICE, ESTS, InventoryView(u, True), DEFAULT, Plan("why", margin=0.02))
                  for u in (0, 0.9))
    assert full.quote_e6 > calm.quote_e6


def test_trades_and_results_count_only_once_known():
    rows = [trade(1, 0.01, traded_ms=10, known=20), trade(2, 0.01, traded_ms=30, known=40)]
    assert known_before(rows, 10) == ([], [])
    assert known_before(rows, 20) == ([rows[0]], [])
    assert known_before(rows, 21) == ([rows[0]], [rows[0]])


@pytest.mark.parametrize("kind", ["logistic", "trees"])
def test_higher_margins_are_learned_to_win_less_often(kind):
    rows = many(lambda r: r.uniform(0, 0.1), lambda r: float(r.random() < 0.4))
    s = LearnedMargin(kind)
    s.fit(rows, rows)
    chance = s.chance([rows[0]["x"]])[0]
    assert chance[0] > 0.8 and chance[-1] < 0.2
    assert s.plan(0.4, rows[0]["x"]).margin in MARGINS


def test_careful_strategy_refuses_when_every_win_has_been_a_loss():
    rows = many(lambda r: r.uniform(0, 0.11), lambda r: 1.0)
    s = LearnedMargin("logistic", careful=True)
    s.fit(rows, rows)
    assert s.plan(0.4, rows[0]["x"]) is RejectReason.NO_EDGE


def test_without_results_the_real_makers_price_is_assumed_right():
    assert (loss_to_informed([]) == MARGINS).all()


def test_recalibration_moves_toward_what_happened():
    rows = many(lambda r: 0.0, lambda r: float(r.random() < 0.7))
    s = RecalibratedFair()
    s.fit(rows, rows)
    assert s.plan(0.4, []).fair == pytest.approx(0.7, abs=0.06)


def test_saved_trades_read_back_the_same(tmp_path):
    rows = [trade(1, 0.01), trade(2, 0.02, paid=None)]
    save_trades(rows, tmp_path / "t.gz")
    assert load_trades(tmp_path / "t.gz") == rows


@pytest.mark.parametrize("direction, side", [("BUY", 1), ("SELL", -1)])
@pytest.mark.parametrize("fair", [0.4, 0.40037, 0.0081, 0.9934])
def test_edges_match_the_quotes_the_bot_really_makes(direction, side, fair):
    price = ComboPrice(fair, fair, fair, fair, (("a", 0.01), ("b", 0.01)), 0)
    for m, edge in zip(MARGINS, edges(fair, side), strict=True):
        q = build_quote(direction, price, ESTS, InventoryView(0, True), DEFAULT, Plan("why", margin=m))
        if np.isnan(edge):
            assert q is RejectReason.PRICE_OUT_OF_RANGE
        else:
            assert q.edge_per_share_e6 == pytest.approx(edge * 1e6, abs=1)


def test_a_margin_that_only_wins_before_rounding_does_not_count():
    [edge] = edges(0.4005, 1, [0.001])  # quotes 0.402, not 0.4015
    assert edge == pytest.approx(0.0015)
    assert not beats(0.0021, edge) and beats(0.0025, edge)


def test_cheap_sell_gets_a_margin_that_leaves_a_valid_price():
    rows = many(lambda r: r.uniform(0.05, 0.11), lambda r: 0.0)  # high margins nearly always win
    s = LearnedMargin("logistic")
    s.fit(rows, rows)
    plan = s.plan(0.008, features(0.008, 0.008, 0.008, 0.008, 2, False, -1, 100, "nfl"))
    assert 0 < plan.margin < 0.008
