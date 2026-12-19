import pytest

from rfqbot.backtest.metrics import compute, max_downswing, max_upswing
from rfqbot.store.decisions import DecisionStore
from rfqbot.types import E6


def store(rfqs=(), fills=(), settlements=(), equity=(50_000,)):
    s = DecisionStore(":memory:")
    s.start_run("t", "conservative", "", {"starting_cash_e6": 50_000 * E6})
    for i, (decision, market, *rest) in enumerate(rfqs):
        category, bet_types, legs = (*rest, "soccer", "moneyline", 2)[:3] if not rest else rest
        s.put("rfqs", rfq_id=f"r{i}", decision=decision, market=market, category=category, bet_types=bet_types,
              legs=legs, same_game=i % 2, reason="STALE_PRICE" if decision == "REJECTED" else None,
              first_event=f"g{i}", near_gap=int(market == "UNKNOWN"))
    for rfq, edge in fills:
        s.put("fills", rfq_id=rfq, ms=1, side="NO", shares_e6=100 * E6, price_e6=600_000, cost_e6=60 * E6,
              expected_pnl_e6=edge * E6)
    for rfq, pnl in settlements:
        s.put("settlements", rfq_id=rfq, ms=2, payout_e6=(60 + pnl) * E6, pnl_e6=pnl * E6)
    for i, x in enumerate(equity):
        s.put("snapshots", ms=i, cash_e6=0, locked_e6=0, pending_e6=0, equity_e6=x * E6, realized_e6=0, es_e6=0,
              positions=0)
    return s


def test_swings_on_a_known_path():
    path = [100, 120, 90, 130, 125]
    down, up = max_downswing(path), max_upswing(path)
    assert (down.amount_e6, down.start, down.end) == (30, 1, 2) and down.pct == pytest.approx(0.25)
    assert (up.amount_e6, up.start, up.end) == (40, 2, 3) and up.pct == pytest.approx(40 / 90)


def test_swings_on_a_flat_path_are_zero():
    assert max_downswing([5, 5]).amount_e6 == 0 and max_upswing([5]).amount_e6 == 0


def test_rates_exclude_unknown_outcomes():
    m = compute(store([("QUOTED", "EXECUTED"), ("QUOTED", "EXPIRED"), ("QUOTED", "UNKNOWN"),
                       ("REJECTED", "EXECUTED"), ("LATE", "EXPIRED")], fills=[("r0", 2)]), "t")
    c = m["counts"]
    assert (c["received"], c["quoted"], c["rejected"], c["late"]) == (5, 3, 1, 1)
    assert (c["expired"], c["executed"], c["unknown"], c["filled"]) == (2, 2, 1, 1)
    assert m["rates"]["quote"] == pytest.approx(3 / 5) and m["rates"]["fill"] == pytest.approx(1 / 2)
    assert m["rates"]["market_execution"] == pytest.approx(2 / 4)


def test_rates_leave_out_every_rfq_close_to_an_outage():
    """Otherwise trades seen just before the outage would count while the unfilled RFQs around them would not."""
    s = store([("QUOTED", "EXECUTED"), ("QUOTED", "EXPIRED"), ("QUOTED", "EXECUTED")], fills=[("r0", 2), ("r2", 2)])
    s.update_rfq("r2", near_gap=1)
    m = compute(s, "t")
    assert m["rates"]["fill"] == 0.5 and m["rates"]["market_execution"] == 0.5


def test_rfqs_still_open_at_the_end_are_counted_apart():
    m = compute(store([("QUOTED", None), ("QUOTED", "EXECUTED")], fills=[("r1", 2)]), "t")
    assert m["counts"]["still_open"] == 1 and m["rates"]["fill"] == 1


def test_data_without_expired_rfqs_has_no_execution_rate():
    m = compute(store([("QUOTED", "EXECUTED")], fills=[("r0", 2)]), "t", trades_only=True)
    assert m["rates"]["market_execution"] is None and m["rates"]["fill"] is None


def test_expected_and_realized_pnl_and_open_positions():
    m = compute(store([("QUOTED", "EXECUTED")] * 3, [("r0", 2), ("r1", 3), ("r2", 4)], [("r0", 40), ("r1", -60)]),
                "t")
    assert m["pnl"]["expected"] == 9 and m["pnl"]["realized"] == -20
    assert m["pnl"]["expected_on_settled"] == 5
    assert m["pnl"]["open_positions"] == 1 and m["pnl"]["open_cost"] == 60


def test_breakdowns_add_up_to_the_totals():
    m = compute(store([("QUOTED", "EXECUTED", "soccer", "moneyline", 2), ("QUOTED", "EXECUTED", "nfl", "totals", 3),
                       ("REJECTED", "EXPIRED", "mixed", "moneyline,totals", 5)], [("r0", 2), ("r1", 3)],
                      [("r0", 40)]), "t")
    for rows in m["breakdowns"].values():
        assert sum(r["received"] for r in rows) == 3 and sum(r["filled"] for r in rows) == 2
        assert sum(r["realized"] for r in rows) == 40 and sum(r["expected"] for r in rows) == 5
    assert {r["group"] for r in m["breakdowns"]["bet_type"]} == {"moneyline", "totals", "mixed"}


def test_no_fills_gives_none_instead_of_a_made_up_rate():
    m = compute(store(), "t")
    assert m["rates"] == {"quote": None, "fill": None, "market_execution": None}
    assert m["pnl"]["realized"] is None and m["pnl"]["interval"] is None


def test_interval_covers_the_total_and_is_repeatable():
    n = 60
    s = store([("QUOTED", "EXECUTED")] * n, [(f"r{i}", 2) for i in range(n)],
              [(f"r{i}", 40 if i % 3 else -60) for i in range(n)])
    lo, hi = compute(s, "t")["pnl"]["interval"]
    assert lo < compute(s, "t")["pnl"]["realized"] < hi and [lo, hi] == list(compute(s, "t")["pnl"]["interval"])


def test_trades_outside_the_sample_count_for_profit_but_not_for_rates():
    """The sample has 4 of 400 requests, 2 of them quoted. So we would have quoted about 200 and filled 2 of them."""
    s = store([("QUOTED", "EXPIRED"), ("QUOTED", "EXPIRED"), ("REJECTED", "EXPIRED"), ("REJECTED", "EXPIRED"),
               ("QUOTED", "EXECUTED"), ("QUOTED", "EXECUTED"), ("REJECTED", "EXECUTED")],
              fills=[("r4", 2), ("r5", 3)], settlements=[("r4", 10)])
    m = compute(s, "t", outside_sample=frozenset({"r4", "r5", "r6"}), feed=(400, 3))
    c = m["counts"]
    assert (c["received"], c["quoted"], c["rejected"], c["expired"]) == (4, 2, 2, 4)
    assert (c["trades"], c["trades_quoted"], c["filled"]) == (3, 2, 2)
    assert m["rates"] == {"quote": 0.5, "fill": pytest.approx(2 / 200), "market_execution": pytest.approx(3 / 400)}
    assert m["pnl"]["expected"] == 5 and m["pnl"]["realized"] == 10
    row = m["breakdowns"]["market_type"][0]
    assert (row["received"], row["quoted"], row["filled"]) == (4, 2, 2)
