import json

from rfqbot.market_data.history import load_history, pick_markets, price_before, read_rows


def market(kind, line=None, title="", volume=1.0, prices=("1", "0"), question="q"):
    return {"sportsMarketType": kind, "line": line, "groupItemTitle": title, "volume": volume, "question": question,
            "outcomePrices": json.dumps(prices), "outcomes": '["Yes", "No"]', "closed": True,
            "gameStartTime": "2026-12-14 20:00:00+00", "conditionId": f"0x{kind}{line}{title}",
            "positionIds": [f"{kind}{line}{title}-0", f"{kind}{line}{title}-1"],
            "clobTokenIds": json.dumps([f"t-{kind}{line}{title}", "x"])}


def test_price_before_never_uses_a_price_from_after_kickoff():
    points = [{"timestamp": 100, "price": 0.4}, {"timestamp": 160, "price": 0.5}, {"timestamp": 300, "price": 1.0}]
    assert price_before(points, 200) == (0.5, 160)
    assert price_before(points, 160) == (0.4, 100)
    assert price_before(points, 50) is None


def test_picks_the_winner_market_and_the_busiest_line_of_each_kind():
    markets = [market("moneyline", title=t) for t in ("A", "Draw (A vs. B)", "B")]
    markets += [market("totals", 2.5, volume=9), market("totals", 3.5, volume=2), market("spreads", -1.5),
                market("both_teams_to_score"), market("soccer_player_goals", 1.5)]
    picked = [(m["sportsMarketType"], m["line"]) for m in pick_markets(markets)]
    assert sorted(picked, key=str) == sorted(
        [("moneyline", None)] * 3 + [("totals", 2.5), ("spreads", -1.5), ("both_teams_to_score", None)], key=str)


def test_unsettled_and_split_markets_are_skipped():
    assert pick_markets([market("totals", 2.5, prices=("0.5", "0.5"))]) == []


def test_saved_rows_become_resolved_legs(tmp_path):
    rows = []
    for m, price in ((market("moneyline", title="A"), 0.5), (market("moneyline", title="Draw (A vs. B)", prices=("0", "1")), 0.26),
                     (market("moneyline", title="B", prices=("0", "1")), 0.24), (market("totals", 2.5), 0.55)):
        rows.append({"game_id": 7, "sport": "soccer", "start_ms": 1_000_000, "known_ms": 8_000_000, "price": price,
                     "price_ms": 940_000, "market": m})
    path = tmp_path / "soccer.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert len(read_rows(tmp_path)) == 4
    legs = load_history(tmp_path)
    assert legs and all(x.event_id == "game:7" and x.known_ms == 8_000_000 for x in legs)
    assert {x.price_age_ms for x in legs} == {60_000}
