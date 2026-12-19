import json

from rfqbot.market_data.client import complete_periods
from rfqbot.market_data.history import balanced_line, load_history, pick_markets, price_before, read_rows


def market(kind, line=None, title="", volume=1.0, prices=("1", "0"), question="q"):
    return {"sportsMarketType": kind, "line": line, "groupItemTitle": title, "volume": volume, "question": question,
            "outcomePrices": json.dumps(prices), "outcomes": '["Yes", "No"]', "closed": True,
            "gameStartTime": "2026-12-14 20:00:00+00", "conditionId": f"0x{kind}{line}{title}",
            "positionIds": [f"{kind}{line}{title}-0", f"{kind}{line}{title}-1"],
            "clobTokenIds": json.dumps([f"t-{kind}{line}{title}", "x"])}


def test_only_complete_price_periods_are_used():
    """Real reply shape: the API adds the latest price and the final result, stamped just before the window ends."""
    reply = [{"timestamp": 0, "price": 0.4, "resolution_seconds": 100}, {"timestamp": 100, "price": 0.5, "resolution_seconds": 100},
             {"timestamp": 198, "price": 0.6, "resolution_seconds": 0}, {"timestamp": 199, "price": 1.0, "resolution_seconds": 0}]
    points = complete_periods(reply)
    assert points == [{"timestamp": 100, "price": 0.4}, {"timestamp": 200, "price": 0.5}]  # stamped when they ended
    assert price_before(points, 200) == (0.5, 200)
    assert price_before(points, 199) == (0.4, 100)
    assert price_before(points, 50) is None


def test_a_price_of_zero_or_one_is_never_a_pregame_price():
    assert price_before([{"timestamp": 100, "price": 1.0}], 200) is None


def test_picks_the_winner_market_both_teams_to_score_and_every_totals_line():
    markets = [market("moneyline", title=t) for t in ("A", "Draw (A vs. B)", "B")]
    markets += [market("totals", 3.5), market("totals", 2.5), market("spreads", -1.5),
                market("both_teams_to_score"), market("soccer_player_goals", 1.5)]
    fixed, totals = pick_markets(markets)
    assert [m["sportsMarketType"] for m in fixed] == ["moneyline"] * 3 + ["both_teams_to_score"]
    assert [m["line"] for m in totals] == [2.5, 3.5]


async def test_totals_line_is_chosen_by_the_pregame_price_and_not_by_volume():
    """Volume includes trading during the game, so it would leak the result into the choice."""
    lines = [market("totals", x + 0.5, volume=1_000 if x == 6 else 1) for x in range(9)]
    asked = []

    async def price(m):
        asked.append(m["line"])
        return 0.95 - 0.11 * m["line"], 0

    chosen, _ = await balanced_line(lines, price)
    assert chosen["line"] == 4.5 and len(asked) <= 5


async def test_lines_without_a_pregame_price_are_skipped():
    async def price(m):
        return None if m["line"] == 1.5 else (0.6, 0)

    chosen, _ = await balanced_line([market("totals", 1.5), market("totals", 2.5)], price)
    assert chosen["line"] == 2.5
    async def nothing(m):
        return None
    assert await balanced_line([market("totals", 1.5)], nothing) is None


def test_unsettled_and_split_markets_are_skipped():
    assert pick_markets([market("totals", 2.5, prices=("0.5", "0.5"))]) == ([], [])


def saved_game(**extra):
    rows = []
    for m, price in ((market("moneyline", title="A"), 0.5), (market("moneyline", title="Draw (A vs. B)", prices=("0", "1")), 0.26),
                     (market("moneyline", title="B", prices=("0", "1")), 0.24), (market("totals", 2.5), 0.55)):
        rows.append({"game_id": 7, "sport": "soccer", "start_ms": 1_000_000, "known_ms": 8_000_000, "price": price,
                     "price_ms": 940_000, "market": m} | extra)
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def test_saved_rows_become_resolved_legs(tmp_path):
    (tmp_path / "soccer.jsonl").write_text(saved_game())
    assert len(read_rows(tmp_path)) == 4
    legs = load_history(tmp_path)
    assert legs and all(x.event_id == "game:7" and x.known_ms == 8_000_000 for x in legs)
    assert {x.price_age_ms for x in legs} == {60_000}


def test_a_saved_game_has_the_same_name_as_in_recorded_data(tmp_path):
    """Otherwise a game found in both places would count twice in the correlation fit."""
    (tmp_path / "soccer.jsonl").write_text(saved_game(slug="epl-cry-mun-2026-12-13-more-markets"))
    assert {x.event_id for x in load_history(tmp_path)} == {"game:epl-cry-mun-2026-12-13"}
