import random
from dataclasses import replace

import pytest

from rfqbot.config import DEFAULT as CFG
from rfqbot.pricing.combo import ComboPrice
from rfqbot.pricing.legs import LegEstimate, RejectReason
from rfqbot.pricing.quote import InventoryView, Quote, build_quote

CALM = InventoryView(0.0, True)


def combo(fair=0.3871, independent=0.341, lo=0.3637, hi=0.4117, moves=(0.01, 0.01), unrelated=0):
    sens = tuple((f"L{i}", m) for i, m in enumerate(moves))
    return ComboPrice(independent, fair, lo, hi, sens, unrelated, (), ())


def quote(direction, price=None, inv=CALM, cfg=CFG):
    price = price or combo()
    ests = {leg: LegEstimate(leg, 0.5, 0.01) for leg, _ in price.leg_sensitivity}
    return build_quote(direction, price, ests, inv, cfg)


def amounts(q: Quote) -> dict[str, int]:
    return {a.name: a.amount_e6 for a in q.adjustments}


def test_each_adjustment_matches_its_rule():
    got = amounts(quote("BUY", combo(moves=(0.01, 0.01, 0.0), unrelated=1), InventoryView(0.75, True)))
    assert got["correlation"] == 46_100
    assert got["base_margin"] == 9_965  # 0.042 * 0.3871 * 0.6129
    assert got["leg_uncertainty"] == 5_000
    assert got["correlation_uncertainty"] == 7_000  # 0.25 * 0.024 + 0.001
    assert got["leg_count"] == 1_000
    assert got["inventory_width"] == 5_000
    assert got["inventory_skew"] == 7_500


def test_independent_plus_adjustments_equals_quote_exactly():
    rng = random.Random(3)
    checked = 0
    for _ in range(2000):
        f, i = rng.uniform(0.001, 0.999), rng.uniform(0.001, 0.999)
        c = combo(f, i, f * rng.random(), min(1, f + 0.1 * rng.random()), [rng.random() / 50] * rng.randint(2, 6))
        side = rng.choice(["BUY", "SELL"])
        q = quote(side, c, InventoryView(rng.random() * 1.2, rng.random() < 0.5))
        if not isinstance(q, Quote):
            continue
        checked += 1
        assert q.independent_e6 + sum(a.amount_e6 for a in q.adjustments) == q.quote_e6
        assert q.quote_e6 % 1000 == 0 and 0 < q.quote_e6 < 1_000_000
        assert q.edge_per_share_e6 >= CFG.min_edge_e6
        assert q.edge_per_share_e6 == (q.quote_e6 - q.fair_e6 if side == "BUY" else q.fair_e6 - q.quote_e6)
    assert checked > 1000


def test_buy_quotes_above_fair_and_sell_quotes_below():
    assert quote("BUY").quote_e6 > 387_100 > quote("SELL").quote_e6


def test_correlation_moves_both_directions_the_same_way():
    assert amounts(quote("BUY"))["correlation"] == amounts(quote("SELL"))["correlation"] == 46_100


def test_below_half_usage_inventory_has_no_effect():
    assert quote("BUY", inv=InventoryView(0.49, True)).quote_e6 == quote("BUY").quote_e6


@pytest.mark.parametrize("direction", ["BUY", "SELL"])
def test_higher_usage_never_improves_price_for_risk_adding_trade(direction):
    edges = [quote(direction, inv=InventoryView(u / 20, True)).edge_per_share_e6 for u in range(21)]
    assert edges == sorted(edges) and edges[-1] > edges[0]


@pytest.mark.parametrize("direction", ["BUY", "SELL"])
def test_risk_reducing_trade_gets_better_price_but_keeps_edge(direction):
    tight = combo(0.05, 0.05, 0.05, 0.05, (0, 0))
    for usage in (0.5, 0.75, 1.0):
        adds, cuts = (quote(direction, tight, InventoryView(usage, flag)) for flag in (True, False))
        assert cuts.edge_per_share_e6 < adds.edge_per_share_e6
        assert cuts.edge_per_share_e6 >= 1_000


def test_sell_quote_rounding_to_zero_is_rejected():
    assert quote("SELL", combo(0.0035, 0.003, 0.0035, 0.0035, (0, 0))) is RejectReason.PRICE_OUT_OF_RANGE


def test_buy_quote_at_or_above_one_is_rejected():
    assert quote("BUY", combo(0.998, 0.997, 0.998, 0.998, (0, 0))) is RejectReason.PRICE_OUT_OF_RANGE


def test_every_adjustment_has_a_non_empty_reason():
    q = quote("BUY", inv=InventoryView(0.8, False))
    assert len({a.name for a in q.adjustments}) == len(q.adjustments) == 8
    assert all(len(a.reason) > 10 for a in q.adjustments)


def test_quote_already_on_a_tick_is_not_moved():
    flat = replace(CFG, base_margin_min=0.01, base_margin_scale=0)
    assert quote("BUY", combo(0.39, 0.39, 0.39, 0.39, (0, 0)), cfg=flat).quote_e6 == 400_000
    assert quote("SELL", combo(0.39, 0.39, 0.39, 0.39, (0, 0)), cfg=flat).quote_e6 == 380_000


def test_reasons_do_not_claim_a_link_between_unrelated_legs():
    q = quote("BUY", combo(fair=0.1934, independent=0.1934, lo=0.1934, hi=0.1934, unrelated=2))
    why = {a.name: a.reason for a in q.adjustments}
    assert "are linked" not in why["correlation"] and "separate" in why["correlation"]
    assert "Fair value runs" not in why["correlation_uncertainty"] and "2 " in why["correlation_uncertainty"]
