import json
from pathlib import Path

from rfqbot.market_data.metadata import category, parse_gamma_market, theme_keys

FIXTURES = json.loads((Path(__file__).parent.parent / "fixtures/gamma_markets.json").read_text())
NFL, EPL = FIXTURES["nfl-sf-lac-2026-12-18"], FIXTURES["epl-liv-tot-2026-12-19"]
POLITICS = FIXTURES["politics"][0]


def legs(markets, text):
    [market] = [m for m in markets if m["question"] == text]
    return parse_gamma_market(market, 1, 2, "live")


def test_two_team_moneyline_has_one_leg_per_team():
    sf, lac = legs(NFL, "49ers vs. Chargers")
    assert (sf.subject, sf.negated, lac.subject, lac.negated) == ("49ers", False, "Chargers", False)
    assert (sf.sport, sf.bet_type, sf.exclusive_event) == ("nfl", "moneyline", False)
    assert sf.leg_id.endswith("880") and lac.leg_id.endswith("881")


def test_spread_line_is_signed_for_each_team():
    fav, dog = legs(NFL, "Spread: 49ers (-1.5)")
    assert (fav.subject, fav.line, dog.subject, dog.line) == ("49ers", -1.5, "Chargers", 1.5)


def test_total_legs_are_over_and_under_with_the_same_line():
    over, under = legs(NFL, "49ers vs. Chargers: O/U 24.5")
    assert (over.subject, over.line, under.subject, under.line) == ("over", 24.5, "under", 24.5)


def test_soccer_three_way_is_exclusive_with_yes_and_no_legs():
    win, not_win = legs(EPL, "Will Liverpool FC win on 2026-12-19?")
    draw, _ = legs(EPL, "Will Liverpool FC vs. Tottenham Hotspur FC end in a draw?")
    assert (win.subject, win.negated, not_win.negated) == ("Liverpool FC", False, True)
    assert draw.subject == "draw" and win.exclusive_event and win.sport == "soccer"


def test_one_game_split_over_several_events_gets_one_event_id():
    events = {m["events"][0]["id"] for m in EPL}
    ids = {parse_gamma_market(m, 1, 2, "live")[0].event_id for m in EPL}
    assert len(events) > 1 and ids == {"game:epl-liv-tot-2026-12-19"}


def test_politics_leg_keeps_position_id_and_order_book_token_apart():
    yes, no = parse_gamma_market(POLITICS, 1, 2, "live")
    assert yes.leg_id.startswith("1144926578") and yes.token_id.startswith("3866719695")
    assert (yes.subject, yes.negated, no.negated, yes.bet_type) == ("yes", False, True, "")


def test_politics_has_no_sport_but_has_a_category():
    info = parse_gamma_market(POLITICS, 1, 2, "live")[0]
    assert info.sport == "" and category(info) == "politics"
    assert category(legs(NFL, "49ers vs. Chargers")[0]) == "nfl"


def test_game_start_time_is_parsed_as_utc():
    assert legs(NFL, "49ers vs. Chargers")[0].start_ms == 1_797_556_500_000


def test_closed_market_status_is_closed():
    assert parse_gamma_market({**POLITICS, "closed": True}, 1, 2, "live")[0].status == "closed"


def test_theme_keys_uses_theme_tag_for_politics_and_event_for_games():
    assert theme_keys(parse_gamma_market(POLITICS, 1, 2, "live")[0]) == ("theme:venezuela", "theme:trump")
    assert theme_keys(legs(EPL, "Will Liverpool FC win on 2026-12-19?")[0]) == ("game:epl-liv-tot-2026-12-19",)


def _sports_market(kind, slug, game_id=None, **kw):
    event = {"id": "77", "slug": slug} | ({"gameId": game_id} if game_id else {})
    return {"conditionId": "0xc", "question": "q", "outcomes": '["Over", "Under"]', "positionIds": ["1", "2"],
            "clobTokenIds": '["3", "4"]', "sportsMarketType": kind, "events": [event], "tags": []} | kw


def test_markets_of_one_game_share_an_event_even_when_the_game_id_is_missing():
    """Polymarket leaves the game ID out of corner markets and some winner markets."""
    goals = _sports_market("totals", "epl-cry-mun-2026-12-13-more-markets", 90114216)
    corners = _sports_market("total_corners", "epl-cry-mun-2026-12-13-total-corners")
    winner = _sports_market("moneyline", "epl-cry-mun-2026-12-13", 90114216)
    other = _sports_market("totals", "epl-ful-mci-2026-12-13-more-markets", 90114217)
    ids = [parse_gamma_market(m, 0, 0, "x")[0].event_id for m in (goals, corners, winner, other)]
    assert ids[0] == ids[1] == ids[2] != ids[3] and ids[0].startswith("game:")


def test_a_date_in_the_name_of_an_ordinary_event_is_not_a_game():
    market = _sports_market("", "fed-decision-by-2026-12-13-extra")
    assert parse_gamma_market(market, 0, 0, "x")[0].event_id == "77"
