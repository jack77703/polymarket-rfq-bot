"""Soccer combos against an independent Poisson calculation written out by hand."""

import math
import os
import time
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from factories import Const, price, soccer

from rfqbot.config import DEFAULT as CFG
from rfqbot.pricing.legs import RejectReason
from rfqbot.pricing.scores import ScoreModel

FAST_S = 1.0 if os.environ.get("CI") else 0.05  # shared GitHub machines can be slow

NO_VOID = replace(CFG, void_probability=0.0)
HOME, AWAY = "Liverpool FC", "Tottenham Hotspur FC"


def chance(test, home=1.7, away=1.0):
    """P(test(home goals, away goals)) for independent Poisson goals."""
    def pois(k, rate):
        return math.exp(-rate) * rate**k / math.factorial(k)

    return sum(pois(h, home) * pois(a, away) for h in range(25) for a in range(25) if test(h, a))


def win(team, **kw):
    return soccer("moneyline", team, **kw)


def team_total(team, side, line):
    return soccer("soccer_team_totals", side, line, question=f"{HOME} vs. {AWAY}: {team} O/U {line}")


def exact(h, a, **kw):
    return soccer("soccer_exact_score", question=f"Exact Score: {HOME} {h} - {a} {AWAY}?", **kw)


LEGS = {
    "home": (win(HOME), lambda h, a: h > a),
    "draw": (win("draw"), lambda h, a: h == a),
    "away": (win(AWAY), lambda h, a: h < a),
    "not draw": (win("draw", negated=True), lambda h, a: h != a),
    "not home": (win(HOME, negated=True), lambda h, a: h <= a),
    "home -1.5": (soccer("spreads", HOME, -1.5), lambda h, a: h - a > 1.5),
    "away +1.5": (soccer("spreads", AWAY, 1.5), lambda h, a: a - h > -1.5),
    "over 0.5": (soccer("totals", "over", 0.5), lambda h, a: h + a > 0.5),
    "under 0.5": (soccer("totals", "under", 0.5), lambda h, a: h + a < 0.5),
    "over 1.5": (soccer("totals", "over", 1.5), lambda h, a: h + a > 1.5),
    "under 1.5": (soccer("totals", "under", 1.5), lambda h, a: h + a < 1.5),
    "over 2.5": (soccer("totals", "over", 2.5), lambda h, a: h + a > 2.5),
    "under 2.5": (soccer("totals", "under", 2.5), lambda h, a: h + a < 2.5),
    "btts": (soccer("both_teams_to_score"), lambda h, a: h > 0 and a > 0),
    "not btts": (soccer("both_teams_to_score", negated=True), lambda h, a: h == 0 or a == 0),
    "home over 1.5": (team_total(HOME, "over", 1.5), lambda h, a: h > 1.5),
    "away under 0.5": (team_total(AWAY, "under", 0.5), lambda h, a: a < 0.5),
    "2-1": (exact(2, 1), lambda h, a: (h, a) == (2, 1)),
}
SIBLINGS = [(LEGS[n][0], chance(LEGS[n][1])) for n in ("home", "draw", "away")]


def combo(*names, model=None, cfg=NO_VOID, siblings=SIBLINGS):
    return price([(LEGS[n][0], chance(LEGS[n][1])) for n in names], model or Const(), cfg, siblings)


def truth(*names):
    return chance(lambda h, a: all(LEGS[n][1](h, a) for n in names))


@pytest.mark.parametrize("names,expected", [
    (("btts", "over 1.5"), 0.517), (("home -1.5", "over 1.5"), 0.295), (("draw", "under 0.5"), 0.067),
    (("draw", "under 2.5"), 0.181), (("draw", "over 2.5"), 0.059),
])
def test_reviewed_cases(names, expected):
    assert truth(*names) == pytest.approx(expected, abs=1.5e-3)
    assert combo(*names).fair == pytest.approx(truth(*names), abs=1e-3)


@pytest.mark.parametrize("names", list(combinations(LEGS, 2)), ids=" + ".join)
def test_every_pair_matches_poisson_or_is_impossible(names):
    out = combo(*names)
    if truth(*names) < 1e-12:
        assert out is RejectReason.IMPOSSIBLE_COMBO
    else:
        assert out.fair == pytest.approx(truth(*names), abs=0.004)


def test_three_legs_match_poisson():
    for names in (("home", "btts", "over 2.5"), ("away +1.5", "under 2.5", "not draw"), ("home", "not btts", "under 2.5")):
        assert combo(*names).fair == pytest.approx(truth(*names), abs=0.004)


def test_impossible_three_way_combination():
    # Each pair can happen. All three cannot: under 2.5 with both scoring means 1-1.
    assert combo("btts", "under 2.5", "home") is RejectReason.IMPOSSIBLE_COMBO


def test_away_side_is_not_confused_with_home():
    assert combo("home", "home over 1.5").fair > combo("home", "home over 1.5").independent + 0.1
    assert combo("away", "home over 1.5").fair < combo("away", "home over 1.5").independent - 0.05


def test_market_prices_are_matched_when_they_differ_from_poisson():
    sib = [(win(HOME), 0.50), (win("draw"), 0.30), (win(AWAY), 0.20)]
    over, btts = (LEGS["over 2.5"][0], 0.50), (LEGS["btts"][0], 0.52)
    with_over = [price([(leg, p), over], cfg=NO_VOID, siblings=sib).fair for leg, p in sib]
    assert sum(with_over) == pytest.approx(0.50)
    no = (LEGS["not btts"][0], 0.48)
    assert price([over, btts], cfg=NO_VOID, siblings=sib).fair + price([over, no], cfg=NO_VOID, siblings=sib).fair \
        == pytest.approx(0.50)


def test_leg_and_its_opposite_split_the_other_leg():
    for leg, yes, no in (("home", "over 2.5", "under 2.5"), ("over 2.5", "draw", "not draw"), ("draw", "btts", "not btts")):
        assert combo(leg, yes).fair + combo(leg, no).fair == pytest.approx(chance(LEGS[leg][1]), abs=1e-6)


def test_never_above_cheapest_leg_and_adding_a_leg_never_raises_it():
    rng, names, checked = np.random.default_rng(2), list(LEGS), 0
    for _ in range(120):
        chosen = [names[i] for i in rng.permutation(len(names))[: rng.integers(2, 5)]]
        noise = {n: float(np.clip(chance(LEGS[n][1]) + rng.normal(0, 0.004), 0.004, 0.996)) for n in chosen}
        pairs = [(LEGS[n][0], noise[n]) for n in chosen]
        whole = price(pairs, siblings=SIBLINGS)
        if isinstance(whole, RejectReason):
            continue
        checked += 1
        assert whole.fair_lo <= whole.fair <= whole.fair_hi <= min(p for _, p in pairs) + 1e-12
        for i in range(len(pairs)):
            part = price(pairs[:i] + pairs[i + 1:], siblings=SIBLINGS)
            if not isinstance(part, RejectReason):
                assert whole.fair <= part.fair + 1e-12
    assert checked > 40


def test_moneyline_must_be_complete():
    assert combo("home", "over 2.5", siblings=SIBLINGS[:2]) is RejectReason.MISSING_SIBLING
    assert combo("draw", "over 2.5", siblings=()) is RejectReason.MISSING_SIBLING
    assert combo("over 1.5", "under 2.5", siblings=()).fair == pytest.approx(truth("over 1.5", "under 2.5"), abs=1e-6)


def test_draw_leg_without_the_exclusive_flag_still_prices():
    leg = replace(LEGS["draw"][0], exclusive_event=False)
    out = price([(leg, truth("draw")), (LEGS["over 2.5"][0], truth("over 2.5"))], cfg=NO_VOID, siblings=SIBLINGS)
    assert out.fair == pytest.approx(truth("draw", "over 2.5"), abs=1e-3)


@pytest.mark.parametrize("prices,ok", [((0.53, 0.31, 0.21), True), ((0.9, 0.9, 0.3), False), ((0.45, 0.25, 0.2), False)])
def test_moneyline_sum_is_scaled_only_when_close_to_one(prices, ok):
    sib = [(leg, p) for (leg, _), p in zip(SIBLINGS, prices, strict=True)]
    out = price([sib[0], (LEGS["over 2.5"][0], 0.5)], siblings=sib)
    assert isinstance(out, RejectReason) != ok
    if not ok:
        assert out is RejectReason.INCONSISTENT_PRICES


def test_contradicting_totals_are_rejected():
    legs = [(LEGS["over 1.5"][0], 0.60), (LEGS["over 2.5"][0], 0.70)]
    assert price(legs, siblings=SIBLINGS) is RejectReason.INCONSISTENT_PRICES


def test_prices_no_real_game_could_have_are_rejected():
    # Both teams scoring is far too likely for so few goals.
    legs = [(LEGS["btts"][0], 0.80), (LEGS["over 2.5"][0], 0.20)]
    assert price(legs, siblings=SIBLINGS) is RejectReason.INCONSISTENT_PRICES


def test_prices_that_bend_the_score_table_too_far_are_rejected():
    # Possible on paper, but both teams scoring this rarely needs a game unlike any real one.
    legs = [(LEGS["btts"][0], 0.30), (LEGS["over 2.5"][0], 0.60)]
    assert price(legs, siblings=SIBLINGS) is RejectReason.INCONSISTENT_PRICES
    loose = price(legs, siblings=SIBLINGS, cfg=replace(CFG, max_grid_divergence=9))
    assert not isinstance(loose, RejectReason)


def test_exact_score_follows_the_order_of_names_in_the_question():
    away_wins = soccer("soccer_exact_score", question=f"Exact Score: {AWAY} 2 - 1 {HOME}?")
    p = chance(lambda h, a: (h, a) == (1, 2))
    assert price([(away_wins, p), (LEGS["away"][0], truth("away"))], siblings=SIBLINGS).fair == pytest.approx(p, abs=1e-3)
    assert price([(away_wins, p), (LEGS["home"][0], truth("home"))], siblings=SIBLINGS) is RejectReason.IMPOSSIBLE_COMBO


def test_unknown_team_name_and_period_legs_are_rejected():
    stranger = soccer("spreads", "Spurs", -1.5)
    assert price([(stranger, 0.3), (LEGS["over 2.5"][0], 0.5)], siblings=SIBLINGS) is RejectReason.AMBIGUOUS_TEAMS
    half = soccer("first_half_totals", "over", 0.5)
    assert price([(half, 0.6), (LEGS["over 2.5"][0], 0.5)], siblings=SIBLINGS) is RejectReason.UNSUPPORTED_COMBO
    other = soccer("soccer_exact_score", question="Exact Score: Any other score?")
    assert price([(other, 0.1), (LEGS["over 2.5"][0], 0.5)], siblings=SIBLINGS) is RejectReason.UNSUPPORTED_COMBO


def test_strength_moves_between_independence_and_the_score_table():
    def at(strength, *names):
        return combo(*names, model=Const(score=ScoreModel(0.0, 0.0, 0.0, strength)))

    none, half, full = (at(s, "home", "over 2.5") for s in (0, 0.5, 1))
    assert none.fair == pytest.approx(none.independent, abs=1e-6)
    assert half.fair == pytest.approx((none.fair + full.fair) / 2)
    # Logic still holds at zero strength.
    assert at(0, "btts", "over 1.5").fair == pytest.approx(truth("btts"), abs=1e-3)
    assert at(0, "over 1.5", "under 2.5").fair == pytest.approx(truth("over 1.5", "under 2.5"), abs=1e-3)
    assert at(0, "btts", "under 1.5") is RejectReason.IMPOSSIBLE_COMBO
    # Over-strong links stop at what the two prices allow.
    assert at(8, "home", "home over 1.5").fair == pytest.approx(truth("home over 1.5"), abs=2e-3)
    assert at(8, "away", "home over 1.5").fair == 0


def test_range_is_wider_when_no_total_is_given():
    model = Const(score=ScoreModel(0.0, 0.0, 0.0))
    unknown = combo("draw", "away under 0.5", model=model)
    narrow = combo("draw", "away under 0.5", model=model, cfg=replace(NO_VOID, neutral_goals=(2.7, 2.7, 2.7)))
    assert unknown.fair == narrow.fair
    assert unknown.fair_hi - unknown.fair_lo > 1.1 * (narrow.fair_hi - narrow.fair_lo)


def test_range_covers_the_low_score_correction():
    wide, fixed = (combo("draw", "under 2.5", model=Const(score=ScoreModel(0.0, lo, hi))) for lo, hi in ((-0.3, 0.3), (0, 0)))
    assert wide.fair_lo < fixed.fair_lo and wide.fair_hi > fixed.fair_hi


def test_low_score_correction_raises_draws_with_few_goals():
    low, high = (combo("draw", "under 1.5", model=Const(score=ScoreModel(dc, dc, dc))).fair for dc in (-0.15, 0.05))
    assert low > high + 0.005


def test_ten_soccer_legs_in_two_games_are_fast():
    picks = ("home", "over 2.5", "btts", "home over 1.5", "not draw")
    legs, siblings = [], []
    for game in ("game:1", "game:2"):
        def move(leg, game=game):
            return replace(leg, event_id=game, leg_id=game + leg.leg_id, market_id=game + leg.market_id)
        legs += [(move(LEGS[n][0]), truth(n)) for n in picks]
        siblings += [(move(leg), p) for leg, p in SIBLINGS]
    start = time.perf_counter()
    out = price(legs, siblings=siblings)
    assert not isinstance(out, RejectReason)
    assert time.perf_counter() - start < FAST_S
