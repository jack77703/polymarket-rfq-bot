import pytest

from rfqbot.backtest.real_trades import fills_by_gap, price_check, resolved_combos


class Rows:
    """The parts of both databases the check reads."""

    def __init__(self):
        self.tables = {"rfqs": [], "quotes": []}

    def add(self, name, fair, plain, traded, same=1, event="g1"):
        self.tables["rfqs"].append({"rfq_id": name, "same_game": same, "trade_price_e6": traded, "first_event": event,
                                    "decision": "QUOTED"})
        self.tables["quotes"] += [
            {"rfq_id": name, "revision": 1, "action": "QUOTE", "fair_e6": 1, "independent_e6": 1},
            {"rfq_id": name, "revision": 2, "action": "QUOTE", "fair_e6": fair, "independent_e6": plain}]

    def rows(self, table, run):
        return self.tables[table]


def test_a_combo_is_decided_by_one_lost_leg_or_by_every_leg():
    legs = {"lost": ["a", "x"], "won": ["b", "c"], "half": ["b", "h"], "open": ["b", "x"]}
    payouts = {"a": 0, "b": 1_000_000, "c": 1_000_000, "h": 500_000}
    assert resolved_combos(legs, payouts) == {"lost": 0.0, "won": 1.0, "half": 0.5}


def test_prices_are_averaged_next_to_the_real_result():
    db = Rows()
    db.add("r1", 400_000, 300_000, 450_000)
    db.add("r2", 200_000, 100_000, 250_000, event="g2")
    db.add("r3", 900_000, 900_000, 900_000)  # not finished, so left out
    [row, *_] = price_check(db, "run", {"r1": 1.0, "r2": 0.0})
    assert (row["combos"], row["paid"]) == (2, 0.5)
    assert [row[k] for k in ("ours", "multiplied", "traded")] == pytest.approx([0.3, 0.2, 0.35])


def test_gain_is_positive_when_our_price_is_closer_to_the_results():
    db = Rows()
    for i in range(40):
        db.add(f"r{i}", 500_000, 100_000, 500_000, event=f"g{i}")
    [row, *_] = price_check(db, "run", {f"r{i}": float(i % 2) for i in range(40)})
    assert row["gain_lo"] > 0 and row["gain"] == pytest.approx(0.16, abs=1e-9)  # 0.41 - 0.25 squared error


def test_same_game_combos_get_their_own_row():
    db = Rows()
    db.add("r1", 400_000, 300_000, 450_000, same=1)
    db.add("r2", 200_000, 200_000, 250_000, same=0)
    names = [r["group"] for r in price_check(db, "run", {"r1": 1.0, "r2": 0.0})]
    assert names == ["All", "Same game", "Separate events"]


def test_fills_are_split_by_how_much_more_the_real_maker_charged():
    db = Rows()
    db.tables |= {"fills": [], "settlements": []}
    for name, traded, expected, pnl in (("r1", 410_000, 1, 5), ("r2", 440_000, 2, -7), ("r3", 600_000, 3, None)):
        db.add(name, 400_000, 400_000, traded)
        db.tables["fills"].append({"rfq_id": name, "expected_pnl_e6": expected * 1_000_000})
        if pnl is not None:
            db.tables["settlements"].append({"rfq_id": name, "pnl_e6": pnl * 1_000_000})
    db.add("r4", 400_000, 400_000, 400_000)
    for r in db.tables["rfqs"]:
        r["direction"] = "BUY"
    rows = fills_by_gap(db, "run")
    assert [(r["combos"], r["fills"], r["settled"], r["expected"], r["realized"]) for r in rows] == [
        (2, 1, 1, 1, 5), (1, 1, 1, 2, -7), (1, 1, 0, 0, 0)]


def test_a_seller_is_compared_the_other_way_round():
    db = Rows()
    db.tables |= {"fills": [], "settlements": []}
    db.add("r1", 400_000, 400_000, 300_000)
    db.tables["rfqs"][0]["direction"] = "SELL"
    assert [r["combos"] for r in fills_by_gap(db, "run")] == [0, 0, 1]
