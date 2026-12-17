import pytest

from rfqbot.engine.fills import paper_fill

BUY = {"direction": "BUY", "shares_e6": 100, "trade_size_e6": 80, "rfq_id": "r", "seed": 1}


def fill(quote, trade, mode, **kw):
    return paper_fill(quote_e6=quote, trade_price_e6=trade, mode=mode, **{**BUY, **kw})


def test_conservative_requires_beating_the_trade_by_one_tick():
    assert fill(411_000, 412_000, "conservative") == 80
    assert fill(412_000, 412_000, "conservative") == 0


def test_optimistic_fills_on_a_tie_but_not_on_a_worse_price():
    assert fill(412_000, 412_000, "optimistic") == 80
    assert fill(413_000, 412_000, "optimistic") == 0


def test_middle_wins_about_half_of_ties_and_is_repeatable():
    wins = [fill(412_000, 412_000, "middle", rfq_id=f"r{i}") > 0 for i in range(1_000)]
    assert wins == [fill(412_000, 412_000, "middle", rfq_id=f"r{i}") > 0 for i in range(1_000)]
    assert sum(wins) == pytest.approx(500, abs=60)


def test_sell_comparison_is_reversed():
    assert fill(301_000, 300_000, "conservative", direction="SELL") == 80
    assert fill(299_000, 300_000, "optimistic", direction="SELL") == 0


def test_fill_is_the_smaller_of_our_size_and_the_trade():
    assert fill(400_000, 412_000, "conservative", shares_e6=30) == 30
